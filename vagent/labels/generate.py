"""Signed-loss label generation (v8, 2026-10-26; paper-draft sec/3_method.tex §predictor, supplementary
controller_spec "Signed risk and interaction calibration", ablation_protocol "Split and predictor-label construction").

    python -m vagent.labels.generate --run <reference run dir or glob> --out <dir> --serve <serve yaml>
        [--calls-every 3] [--max-slots 16] [--state mixed|full_text|ref] [--multi 1] [--concurrency 16]
        [--shard i/n] [--episodes N] [--xml-max-chars 1000] [--doc-xml-max-chars 2000] [--dry-run]

For every sampled call t of every episode of the reference run, one compression state S_t is drawn over the
history slots (the images of every image-bearing message but the last) from the candidate bank
(vagent/memory/bank.py: img, img_text, thumb_text, text, placeholder):
    full_text  every slot img_text (the Full+T reference state)
    ref        every slot img (the recorded image-only prompt)
    mixed      (default) with p 0.4 full_text, p 0.15 ref, else a deployment-style state: a random frontier,
               slots older than it drawn from {thumb_text 0.3, text 0.5, placeholder 0.2}, newer ones img_text
Forwards per (call, state): one reference forward scoring the recorded reply y_t under H_t^{S_t} (rep "ref"), then
for each sampled slot i and every legal (non-expanding, available) move r != S_t[i] one forward under
H_t^{S_t, i->r} (single-slot rows), then `--multi` random multi-slot plans (rows rep "multi", for the interaction
residual). Rows go to labels.jsonl (then labels.parquet):
    episode_id call_id step call_index n_calls n_groups state_kind state (rep per slot) slot_group slot_step slot_url
    rep nll nll_per_tok n_out prompt_tokens cached_tokens latency_s tail_ok cost_from cost_to img_tokens text_tokens
    p_slot source changes(multi)
The label of (t, i, r) is nll(t,i,r) - nll(t,ref) per reply token at t, plus the same difference at the later
sampled calls t' of the same episode and state family (future consumers; aggregation with the declared weights is
the predictor trainer's job, not this script's). Sampling probabilities are recorded (p_slot).
Resume: rows already in labels.jsonl are skipped (key episode/call/state/slot/rep).
v11 (2026-10-29): `--ref-repeat 1` (default) scores the reference state a second time (rep "ref2"; the prefix cache is
reset first), so |nll(ref) - nll(ref2)| measures the per-call noise floor a label has to clear; the label sbatch now
serves with VLLM_BATCH_INVARIANT=1 so this floor is the model's own, not the batching's.
v12 (2026-11-08): `--compact pool` (with `--pool-scale 2|4`) makes thumb_text the pooled level of the training bank
(vagent/memory/bank.py compact: pool; the serve yaml must have --enable-mm-embeds). A forward whose prompt holds a
marker goes out through the image_embeds path (vLLM takes all raw or all embeds, so every image of that prompt is sent
as features of the served checkpoint's vision tower, vagent/vision/features.PooledFeatureProvider), exactly as the
hist_learned / hist_pool egress does online. The embeds path is not bit-identical to vLLM's own image encoding, so a
label must not mix the two: for a state without a pooled slot a third reference row `ref_emb` scores the reference
state through the embeds path, and the trainer (vagent.controller.predictor) takes it as the baseline of the rows
that went through that path (`n_pooled_parts` > 0); `--embeds-all 1` sends every forward as embeds instead (small
runs). Labels of the adapted checkpoints (B / C) are generated this way, with their own reference runs and serve.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vagent.config import load_yaml, replica_urls
from vagent.labels.nll import NLLScorer
from vagent.labels.reference import Call, ReferenceRun, Slot, render_assignment
from vagent.memory.bank import REPS, Bank

MIXED_P_FULL, MIXED_P_REF = 0.4, 0.15
MIXED_REPS, MIXED_W = ("thumb_text", "text", "placeholder"), (0.3, 0.5, 0.2)


def sample_calls(calls: list[Call], every: int) -> list[int]:
    if not calls:
        return []
    idx = list(range(0, len(calls), max(1, every)))
    if idx[-1] != len(calls) - 1:
        idx.append(len(calls) - 1)
    return idx


def sample_slots(call: Call, max_slots: int, rng: random.Random) -> list[Slot]:
    if max_slots <= 0 or len(call.slots) <= max_slots:
        return list(call.slots)
    return sorted(rng.sample(call.slots, max_slots), key=lambda s: (s.group, s.part_i))


def sample_state(call: Call, kind: str, bank: Bank | None, rng: random.Random) -> tuple[str, list[str]]:
    """(state kind, rep per slot). Unavailable text falls back to the image-only forms."""
    n = len(call.slots)
    if kind == "mixed":
        u = rng.random()
        kind = "full_text" if u < MIXED_P_FULL else "ref" if u < MIXED_P_FULL + MIXED_P_REF else "deploy"
    if kind == "ref":
        return kind, ["img"] * n
    if kind == "full_text":
        reps = ["img_text"] * n
    else:
        frontier = rng.randint(0, n)   # slots older than this (by order) are compressed
        reps = [rng.choices(MIXED_REPS, MIXED_W)[0] if i < frontier else "img_text" for i in range(n)]
    if bank is not None:
        reps = [r if bank.available(r, s.text, s.url) else ("img" if r in ("img_text",) else "placeholder" if r == "text"
                else "img" if r == "thumb_text" else r) for r, s in zip(reps, call.slots)]
    return kind, reps


def _key(row: dict) -> tuple:
    return (row["episode_id"], row["call_id"], row.get("state_kind", ""), row.get("slot_group", -1),
            row.get("slot_url", ""), row["rep"], json.dumps(row.get("changes"), sort_keys=True) if row.get("changes") else "")


def plan(ref: ReferenceRun, episodes: list[dict], every: int, max_slots: int, state_kind: str, multi: int,
         bank: Bank | None, render: bool, seed: str = "v8", ref_repeat: bool = False, ref_emb: bool = False) -> list[dict]:
    """The forwards, in prefix-sharing order (per call: ref [, ref2] [, ref_emb], then slot by slot, then multi plans).
    Without a bank (dry run) every slot gets the full move set of the state's reps. `ref_emb` (compact: pool without
    --embeds-all): the reference state once more through the embeds path when the state itself has no pooled slot."""
    out = []
    for ep in episodes:
        calls = ref.calls(ep, render=render)
        for ci in sample_calls(calls, every):
            c = calls[ci]
            rng = random.Random(f"{seed}/{c.episode_id}/{c.call_id}")
            skind, state = sample_state(c, state_kind, bank, rng)
            slots = sample_slots(c, max_slots, rng)
            p_slot = min(1.0, max_slots / len(c.slots)) if (max_slots > 0 and c.slots) else 1.0
            base = {"episode_id": c.episode_id, "call_id": c.call_id, "step": c.step, "call_index": ci,
                    "n_calls": len(calls), "n_groups": c.n_groups, "n_slots": len(c.slots), "ref_prompt_tokens": c.prompt_tokens,
                    "state_kind": skind, "state": state, "p_slot": p_slot}
            out.append({**base, "rep": "ref", "slot_group": -1, "slot_step": -1, "slot_url": "", "_call": c, "_slot": None})
            if ref_repeat:   # v11: the same forward again -> the measurement noise floor of a label (|ref - ref2|)
                out.append({**base, "rep": "ref2", "slot_group": -1, "slot_step": -1, "slot_url": "", "_call": c, "_slot": None})
            if ref_emb and "thumb_text" not in state:   # v12: the baseline of the moves that go out as image_embeds
                out.append({**base, "rep": "ref_emb", "slot_group": -1, "slot_step": -1, "slot_url": "", "_call": c, "_slot": None})
            idx_of = {id(s): i for i, s in enumerate(c.slots)}
            for s in slots:
                i = idx_of[id(s)]
                cur = state[i]
                if bank is not None:
                    moves = bank.legal_moves(cur, s.url, s.text)
                else:
                    moves = ["text", "placeholder"] if cur == "img" else [r for r in ("thumb_text", "text", "placeholder") if r != cur]
                for r in moves:
                    out.append({**base, "rep": r, "rep_from": cur, "slot_group": s.group, "slot_step": s.step, "slot_url": s.url,
                                "slot_index": i, "source": s.source, "_call": c, "_slot": s})
            for _ in range(multi):
                movable = [(i, s) for i, s in enumerate(c.slots)
                           if (bank.legal_moves(state[i], s.url, s.text) if bank else state[i] != "placeholder")]
                if len(movable) < 2:
                    break
                k = rng.randint(2, min(4, len(movable)))
                chosen = rng.sample(movable, k)
                changes = []
                for i, s in chosen:
                    moves = bank.legal_moves(state[i], s.url, s.text) if bank else ["placeholder"]
                    changes.append({"slot_index": i, "slot_group": s.group, "slot_url": s.url, "to": rng.choice(moves)})
                out.append({**base, "rep": "multi", "slot_group": -2, "slot_step": -1, "slot_url": "",
                            "changes": sorted(changes, key=lambda x: x["slot_index"]), "_call": c, "_slot": None})
    return out


def estimate(rows: list[dict]) -> dict:
    """Dry-run numbers: forwards and a rough prefill estimate (tokens after the earliest changed slot are uncached)."""
    toks = 0.0
    for r in rows:
        p = r.get("ref_prompt_tokens") or 0
        if r["rep"] in ("ref", "ref2", "ref_emb"):
            toks += p
        else:
            g = r["slot_group"] if r["slot_group"] >= 0 else min(c["slot_group"] for c in r["changes"])
            toks += p * max(1.0 - (g + 0.5) / max(r["n_groups"], 1), 0.05)
    return {"forwards": len(rows), "ref_forwards": sum(r["rep"] == "ref" for r in rows),
            "multi_forwards": sum(r["rep"] == "multi" for r in rows), "est_prefill_tokens": int(toks),
            "episodes": len({r["episode_id"] for r in rows}), "calls": len({(r["episode_id"], r["call_id"]) for r in rows})}


def render_rows_prompt(c: Call, state: list[str], bank: Bank, changes: dict[int, str]) -> list[dict]:
    """The prompt at call c under `state` with the slot changes applied ({slot_index: rep})."""
    parts = []
    for i, s in enumerate(c.slots):
        r = changes.get(i, state[i])
        parts.append(bank.render(r, s.url, s.text, s.short))
    return render_assignment(c.request["messages"], c.slots, parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="reference run dir (or a glob matching exactly one)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--serve", help="serve yaml (replica URLs, model); not needed for --dry-run")
    ap.add_argument("--calls-every", type=int, default=3)
    ap.add_argument("--max-slots", type=int, default=16)
    ap.add_argument("--state", default="mixed", choices=["mixed", "full_text", "ref"])
    ap.add_argument("--multi", type=int, default=1, help="multi-slot plans per call (interaction residual rows)")
    ap.add_argument("--ref-repeat", type=int, default=1, help="v11: score the reference state twice (rep ref2) for the noise floor")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=0, help="first N episodes only (0 = all)")
    ap.add_argument("--shard", default="0/1", help="i/n: episodes i::n (several jobs on one run; merge the outputs)")
    ap.add_argument("--xml-max-chars", type=int, default=1000)
    ap.add_argument("--doc-xml-max-chars", type=int, default=2000,
                    help="document text cap (the v3 document configs use xml_max_chars 2000; GUI keeps 1000)")
    ap.add_argument("--min-text-chars", type=int, default=120)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer name (default: the serve model); 'chars' in tests")
    ap.add_argument("--compact", default="thumb", choices=["thumb", "pool"], help="thumb_text = native thumbnail | pooled level")
    ap.add_argument("--pool-scale", type=int, default=2, help="pooled level with --compact pool: 2 (tokens/4) or 4 (tokens/16)")
    ap.add_argument("--features", default="hf", choices=["hf", "zeros"], help="pooled features: the serve model's vision tower | zeros (tests)")
    ap.add_argument("--pool-device", default="cuda")
    ap.add_argument("--embeds-all", type=int, default=0, help="--compact pool: 1 = every forward as features (no ref_emb rows); 0 = only forwards with a marker, plus ref_emb")
    a = ap.parse_args(argv)

    runs = sorted(glob.glob(a.run)) if any(ch in a.run for ch in "*?[") else [a.run]
    runs = [r for r in runs if Path(r, "manifest.json").exists()]
    if len(runs) != 1:
        raise SystemExit(f"--run must match exactly one run dir, got {runs}")
    ref = ReferenceRun(runs[0], xml_max_chars=a.xml_max_chars, min_text_chars=a.min_text_chars,
                       doc_xml_max_chars=a.doc_xml_max_chars)
    episodes = [e for e in ref.episodes() if e.get("status") != "failed"]
    si, sn = (int(x) for x in a.shard.split("/"))
    episodes = episodes[si::sn]
    if a.episodes:
        episodes = episodes[:a.episodes]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.dry_run:
        rows = plan(ref, episodes, a.calls_every, a.max_slots, a.state, a.multi, None, render=False, ref_repeat=bool(a.ref_repeat),
                    ref_emb=a.compact == "pool" and not a.embeds_all)
        est = estimate(rows)
        est.update({"run": runs[0], "dataset": ref.dataset_cfg["name"], "n_episodes": len(episodes), "state": a.state})
        print(json.dumps(est, indent=1))
        return est

    serve = load_yaml(a.serve) if a.serve else ref.manifest["serve"]
    urls = replica_urls(serve)
    model = serve.get("served_model_name") or serve["model"]
    from vagent.labels.nll import tokenizer_for
    tok = tokenizer_for(a.tokenizer or serve["model"])
    bank = Bank({**(serve.get("vision") or {}), **{k: v for k, v in (serve.get("mm_processor_kwargs") or {}).items()
                                                   if k in ("min_pixels", "max_pixels")}},
                lambda t: len(tok(t, add_special_tokens=False)["input_ids"]), out / "thumbs",
                compact=a.compact, pool_scale=a.pool_scale)
    provider, embeds_all = None, bool(a.embeds_all) and a.compact == "pool"
    ref_emb = a.compact == "pool" and not embeds_all
    if a.compact == "pool":
        from vagent.vision.features import get_provider
        from vagent.trace.transport import embeds_dir
        # file-referenced parts cost disk, not RAM: hold the unpooled parts of a whole episode (~600 x 31 MB)
        big = embeds_dir() is not None
        provider = get_provider(a.features, serve["model"], device=a.pool_device, vision=bank.vision, scales=(a.pool_scale,),
                                cache_items=1200 if big else 512, full_cache_items=600 if big else 160)
    scorers = [NLLScorer(u, model, tok) for u in urls]
    labels_path = out / "labels.jsonl"
    done: set[tuple] = set()
    if labels_path.exists():
        for line in open(labels_path):
            if line.strip():
                done.add(_key(json.loads(line)))
    meta = {"run": runs[0], "dataset": ref.dataset_cfg["name"], "serve_model": serve["model"], "reps": list(REPS),
            "state": a.state, "multi": a.multi, "calls_every": a.calls_every, "max_slots": a.max_slots,
            "xml_max_chars": ref.xml_max_chars, "min_text_chars": a.min_text_chars, "shard": a.shard,
            "compact": a.compact, "pool_scale": a.pool_scale if a.compact == "pool" else None, "embeds_all": embeds_all,
            "ref_emb": ref_emb,
            "started_at": time.time(), "n_episodes": len(episodes), "resumed_rows": len(done)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    lock = threading.Lock()
    stats = {"ok": 0, "failed": 0, "cache_retry": 0, "skipped": 0}
    fh = open(labels_path, "a")

    def write(row: dict):
        with lock:
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()

    def do(row: dict, scorer: NLLScorer):
        c: Call = row.pop("_call")
        s: Slot | None = row.pop("_slot")
        state = row["state"]
        if row["rep"] in ("ref", "ref2", "ref_emb"):
            changes = {}
        elif row["rep"] == "multi":
            changes = {ch["slot_index"]: ch["to"] for ch in row["changes"]}
        else:
            changes = {row["slot_index"]: row["rep"]}
            row["cost_from"] = bank.cost(state[row["slot_index"]], s.url, s.text, s.short)
            row["cost_to"] = bank.cost(row["rep"], s.url, s.text, s.short)
            row["img_tokens"] = bank.img_tokens(s.url)
            row["text_tokens"] = bank.text_tokens(s.text) if s.text else 0
        msgs = render_rows_prompt(c, state, bank, changes)
        if provider is not None:
            from vagent.vision.features import embed_messages
            msgs, n_parts, n_mk = embed_messages(msgs, bank.marker_info, provider, all_images=embeds_all or row["rep"] == "ref_emb", who="labels")
            row["n_embeds_parts"], row["n_pooled_parts"] = n_parts, n_mk
        res = scorer.score(msgs, c.request.get("tools"), c.reply)
        if not res.get("ok") and res.get("cache_hit"):
            with lock:
                stats["cache_retry"] += 1
            scorer.reset_prefix_cache()
            res = scorer.score(msgs, c.request.get("tools"), c.reply)
        row.update({k: v for k, v in res.items() if k != "ok"})
        row["ok"] = bool(res.get("ok"))
        with lock:
            stats["ok" if row["ok"] else "failed"] += 1
        write(row)

    t_start = time.time()
    n_total = 0
    with ThreadPoolExecutor(max_workers=a.concurrency * len(scorers)) as pool:
        for ei, ep in enumerate(episodes):
            rows = plan(ref, [ep], a.calls_every, a.max_slots, a.state, a.multi, bank, render=True, ref_repeat=bool(a.ref_repeat),
                        ref_emb=ref_emb)
            futs = []
            for i, row in enumerate(rows):
                if _key(row) in done:
                    stats["skipped"] += 1
                    continue
                n_total += 1
                futs.append(pool.submit(do, row, scorers[i % len(scorers)]))
            for f in futs:
                f.result()
            el = time.time() - t_start
            print(f"[{ei + 1}/{len(episodes)}] {ep['episode_id']}: {len(rows)} forwards; total ok {stats['ok']} "
                  f"failed {stats['failed']} skipped {stats['skipped']} cache_retry {stats['cache_retry']}; "
                  f"{el / 60:.1f} min, {stats['ok'] / max(el, 1):.2f} fwd/s", flush=True)
    fh.close()
    meta.update({"finished_at": time.time(), "stats": stats, "n_forwards": n_total})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    try:
        import pandas as pd
        df = pd.read_json(labels_path, lines=True)
        df.to_parquet(out / "labels.parquet", index=False)
        print(f"wrote {len(df)} rows -> {out / 'labels.parquet'}")
    except Exception as e:   # parquet is a convenience; the jsonl is the record
        print(f"parquet conversion failed: {e!r}")
    print(json.dumps(stats))
    return stats


if __name__ == "__main__":
    main()
