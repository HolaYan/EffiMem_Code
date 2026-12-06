"""Step 6 (v13, E3): efficiency on vLLM with the main paper's measurements (plan-v13 §4, §5 E3).

Start the server with the main Qwen3-VL-8B serve config plus --enable-mm-embeds (configs/serve/
qwen3vl8b_dev1_v9A_embeds.yaml: one L40S, 0.84 GPU memory, prefix caching, prompt token details), then:

    python experiments/compact_restore/measure_vllm.py --url http://127.0.0.1:8001 --served-model qwen3-vl-8b \
        --index data/k16r/slidevqa_test_index.json --root data/SlideVQA --ocr ... \
        --conditions full,k16,k16r,colqwen-1,colqwen-1+k16r --residual k16r=runs/v13/k16r/k16r.pt \
        --choices colqwen=runs/v13/choices/colqwen_test.json --out runs/v13/vllm/svqa_test

Order: condition by condition; within a condition decks in sorted order and each deck's questions back to back
(the same rule for every condition, so prefix reuse across a deck's questions is treated alike). The prefix cache is
reset between conditions (POST /reset_prefix_cache; needs VLLM_SERVER_DEV_MODE=1 on the server - otherwise restart
the server per condition and say so). The first deck of each condition is run once as warm-up and not recorded.

Per question: resident KV = peak kv_cache_usage while the request runs x KV pool tokens; U = prompt - cached tokens;
time = client-side work for this question (deck encode + memories / n_q, ColQwen2 encode / n_q + query from the
choices file, request serialisation) + request wall time. Summary (summary.json): per condition the mean resident KV,
total U, total time, their ratios to full, and the answers' scores (for the HF / vLLM parity check, compare_preds.py).
GPU memory of the shared vLLM arena is not reported (identical by construction); the client's own GPU peak and
ColQwen2's peak are recorded separately for the table note.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compact_restore.common import Timer, env_info, git_rev, jsonl_append, read_jsonl  # noqa: E402
from experiments.compact_restore.evaluate import choose, score_row  # noqa: E402


def deck_parts(cond, pages, mem, restore, raw_pages):
    """Content parts per page for one question."""
    from vagent.k16r import conditions as C
    from vagent.k16r import serving as V
    if cond.name == "full":
        return [V.image_url_part(b) for b in raw_pages]
    feats, grids, _ = C.page_inputs(cond, pages, mem, restore)
    return [V.embeds_part(f, g) for f, g in zip(feats, grids)]


def run_condition(cond, names, store, ocr, tower, residuals, choices, choice_cost, a, rows_path, poller, cap, post=None,
                  record=True, done=frozenset()):
    import torch

    from vagent.k16r import conditions as C
    from vagent.k16r import data as D
    from vagent.k16r import serving as V
    for name in names:
        if (name, cond.name) in done:
            continue
        deck = store.get(name)
        texts = D.page_texts(ocr, deck.name, deck.n)
        nq = len(deck.questions)
        mem, pages = None, None
        with Timer() as tw, torch.no_grad():
            if cond.name != "full":
                pages = tower.encode(deck.pages)
                used = set() if cond.mem == "native" else {cond.mem}
                mem = C.deck_memories(pages, used - {"k16"}, residuals, tower.device)
        for q in deck.questions:
            restore = choose(cond.selector, q, deck, texts, choices) if cond.selector else None
            with Timer(sync=False) as ts:
                parts = deck_parts(cond, pages, mem, restore, deck.pages)
                msgs = V.request_messages(q.question, deck.n, texts, parts)
            (resp, wall), peak = poller.run(lambda: V.chat(a.url, a.served_model, msgs, a.max_tokens, post=post))
            if not record:
                continue
            prompt, cached, completion = V.usage_tokens(resp)
            pred = (resp["choices"][0]["message"].get("content") or "").strip()
            sel_cost = 0.0
            if cond.selector in choice_cost:
                c = choice_cost[cond.selector].get(q.qa_id) or {}
                sel_cost = float(c.get("encode_s", 0.0)) + float(c.get("query_s", 0.0))
            row = {"qa_id": q.qa_id, "deck": deck.name, "cluster": deck.cluster, "cond": cond.name, "pred": pred,
                   **score_row(a.data, pred, q), "pred_words": len(pred.split()), "prompt_tokens": prompt,
                   "cached_tokens": cached, "uncached_tokens": prompt - cached, "completion_tokens": completion,
                   "kv_peak_frac": peak, "kv_peak_tokens": peak * cap if cap else None, "t_request": wall,
                   "t_client_write": tw.s / nq, "t_serialize": ts.s, "t_selector": sel_cost,
                   "t_total": wall + tw.s / nq + ts.s + sel_cost, "restored": restore}
            jsonl_append(rows_path, row)


def summarize(rows: list[dict], conds: list[str]) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["cond"], []).append(r)
    out = {}
    for c, rs in by.items():
        kv = [r["kv_peak_tokens"] for r in rs if r.get("kv_peak_tokens") is not None]
        key = "em" if "f1" in rs[0] else "score"
        out[c] = {"n": len(rs), "kv_mean_tokens": sum(kv) / len(kv) if kv else None,
                  "u_total": sum(r["uncached_tokens"] for r in rs), "time_total_s": sum(r["t_total"] for r in rs),
                  "prompt_total": sum(r["prompt_tokens"] for r in rs),
                  "quality": sum(r[key] for r in rs) / len(rs) * (100 if key == "em" else 1), "quality_metric": key}
    f = out.get("full")
    for c, s in out.items():
        if f:
            s["kv_ratio"] = s["kv_mean_tokens"] / f["kv_mean_tokens"] if s["kv_mean_tokens"] and f["kv_mean_tokens"] else None
            s["u_ratio"] = s["u_total"] / f["u_total"] if f["u_total"] else None
            s["time_ratio"] = s["time_total_s"] / f["time_total_s"] if f["time_total_s"] else None
    return {"conditions": {c: out[c] for c in conds if c in out}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--served-model", default="qwen3-vl-8b")
    ap.add_argument("--data", choices=["slidevqa", "ldu"], default="slidevqa")
    ap.add_argument("--index", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--residual", nargs="*", default=[])
    ap.add_argument("--choices", nargs="*", default=[])
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct", help="checkpoint whose vision tower the client loads")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-decks", type=int, default=None)
    ap.add_argument("--no-reset", dest="reset", action="store_false")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch

    from vagent.k16r import conditions as C
    from vagent.k16r import data as D
    from vagent.k16r import residual as R
    from vagent.k16r import serving as V
    conds = [C.parse(x) for x in a.conditions.split(",") if x.strip()]
    if conds and conds[0].name != "full":
        print("note: put full first; ratios are relative to it", flush=True)
    residuals = {n: R.load(p, a.device) for n, p in (s.split("=", 1) for s in a.residual)}
    choices, choice_cost = {}, {}
    for s in a.choices:
        n, p = s.split("=", 1)
        d = json.load(open(p))
        choices[n] = d["choices"]
        if "cost" in d:
            choice_cost[n] = d["cost"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = {(r["deck"], r["cond"]) for r in read_jsonl(rows_path)}
    store = D.DeckStore(a.index, root=a.root)
    ocr = D.load_ocr(a.ocr)
    tower = V.VisionTower(a.model, a.device)
    poller = V.KVPoller(a.url)
    cap = poller.capacity().get("kv_capacity_tokens")
    names = sorted(store.names())[:a.max_decks] if a.max_decks else sorted(store.names())
    meta = {"args": vars(a), "env": env_info(), "git": git_rev(), "kv_capacity_tokens": cap, "n_decks": len(names)}
    json.dump(meta, open(out / f"run_{int(time.time())}.json", "w"), indent=1)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for c in conds:
        if a.reset:
            import httpx
            try:
                httpx.post(a.url.rstrip("/") + "/reset_prefix_cache", timeout=30).raise_for_status()
            except Exception as e:
                print(f"warning: prefix cache not reset before {c.name} ({e!r}); restart the server per condition",
                      flush=True)
        run_condition(c, names[:1], store, ocr, tower, residuals, choices, choice_cost, a, rows_path, poller, cap,
                      record=False)
        run_condition(c, names, store, ocr, tower, residuals, choices, choice_cost, a, rows_path, poller, cap, done=done)
        print(f"{c.name}: done", flush=True)
    s = summarize(read_jsonl(rows_path), [c.name for c in conds])
    s["client_gpu_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
    s["colqwen_peak_gb"] = {n: json.load(open(p)).get("peak_gb") for n, p in (x.split("=", 1) for x in a.choices)}
    s["kv_capacity_tokens"] = cap
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print(json.dumps(s["conditions"], indent=1))


if __name__ == "__main__":
    main()
