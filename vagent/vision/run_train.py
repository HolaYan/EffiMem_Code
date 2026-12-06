"""B / C training and A / B / C fixed-state evaluation (v9, 2026-10-27).

    python -m vagent.vision.run_train --data slidevqa --cond C --out runs_vision/svqa_C [--steps 2000 ...]
    python -m vagent.vision.run_train --data slidevqa --cond B --out runs_vision/svqa_B
    python -m vagent.vision.run_train --data slidevqa --cond A --out runs_vision/svqa_A            # eval only
    python -m vagent.vision.run_train --data androtmem --cond A --eval-split dev --adapter runs_vision/svqa_C/adapter.pt

Conditions: A = original reader (no adaptation; --adapter loads one for cross-domain / cross-checkpoint eval),
B = full-history vision-LoRA SFT, C = mixed-history training (states.sample_state: budgets, batch time, p_full).
B and C see the same (record, t) sequence (one RNG for the sample order, another for C's states), the same
labels, LoRA scope/rank/init and number of updates: matched exposures by construction; input lengths differ and
are logged. Evaluation (every --eval-every steps and at the end), on fixed eval points with frozen states:
    full   every history item a full image            comp  allocator_v1 at --eval-budget (frozen per point)
    text   every history item text                   each: mean NLL per target token, plus visual retention
Written: <out>/log.jsonl, <out>/eval_points.json (the frozen states), <out>/adapter.pt (LoRA weights) and, with
--merge-out, a merged HF checkpoint directory for vLLM.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from vagent.vision import data as D
from vagent.vision import states as S
from vagent.vision.families import FAMILIES, family_of, make_family
from vagent.vision.lora import (attach_vision_lora, load_lora_state_dict, lora_state_dict, merge_into_base,
                                trainable_report)
from vagent.vision.train import HistTrainer


def load_records(a, split: str) -> list[D.HistRecord]:
    if a.data == "slidevqa":
        ocr = json.load(open(a.ocr))["pages"] if a.ocr else None
        n = a.n_train if split == "train" else a.n_eval
        return D.slidevqa_records(a.root or "data/SlideVQA/hf", split, n, ocr, seed=a.seed if split == "train" else 0)
    ds = json.load(open(a.splits))["parts"][split]
    import yaml
    cfg = yaml.safe_load(open(a.dataset_cfg))
    recs = D.androtmem_records(cfg["gt_file"], cfg["image_root"], set(map(str, ds)), xml_max_chars=a.xml_max_chars)
    if split != a.train_split and a.n_eval and len(recs) > a.n_eval:   # a fixed subset of the eval split
        recs = random.Random(0).sample(sorted(recs, key=lambda r: r.record_id), a.n_eval)
    return recs


def eval_points(a, trainer: HistTrainer, recs: list[D.HistRecord]) -> list[dict]:
    rng = random.Random(1234)
    pts = D.eval_points(recs, per_record=1 if a.data == "slidevqa" else a.eval_per_record, rng=rng,
                        min_history=3, max_t=a.max_t)
    out = []
    ph = trainer.count_text(D.PLACEHOLDER)
    for rec, t in pts:
        items = D.history_items(rec, t, trainer.count_text, ph, family=trainer.family)
        st = S.eval_state(items, a.eval_budget)
        out.append({"record_id": rec.record_id, "t": t, "comp": st["levels"], "cost_full": sum(
            S.level_cost("full", it["img_tokens"], it["hw"], it["text_tokens"], ph, it.get("level_tokens")) for it in items),
            "_rec": rec})
    return out


def evaluate(trainer: HistTrainer, points: list[dict], conds=("full", "comp", "text")) -> dict:
    res = {}
    for cond in conds:
        ls, ret, toks, fails = [], [], [], 0
        for p in points:
            rec, t = p["_rec"], p["t"]
            levels = p["comp"] if cond == "comp" else [cond] * t
            try:
                l, info = trainer.eval_loss(rec, t, levels)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                fails += 1
                continue
            ls.append(l)
            ret.append(info["n_visual_history"] / max(t, 1))
            toks.append(info["prompt_tokens"])
        res[cond] = {"nll": sum(ls) / max(len(ls), 1), "n": len(ls), "oom": fails,
                     "visual_history_frac": sum(ret) / max(len(ret), 1), "prompt_tokens": sum(toks) / max(len(toks), 1)}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=("slidevqa", "androtmem"), required=True)
    ap.add_argument("--cond", choices=("A", "B", "C"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--root", default=None)
    ap.add_argument("--ocr", default="data/ocr_cache/slidevqa_hf_rapidocr.json")
    ap.add_argument("--splits", default="configs/splits/androtmem.json")
    ap.add_argument("--dataset-cfg", default="configs/datasets/androtmem.yaml")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--eval-split", default=None, help="slidevqa: val (default); androtmem: dev (default)")
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-eval", type=int, default=100)
    ap.add_argument("--eval-per-record", type=int, default=2)
    ap.add_argument("--max-t", type=int, default=24, help="GUI decision steps t <= max_t (memory cap of the full condition)")
    ap.add_argument("--xml-max-chars", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--lora-blocks", default=None, help="zero-based vision blocks (default: the family's last four; Qwen3-VL 23-26)")
    ap.add_argument("--family", default="auto", choices=("auto",) + FAMILIES, help="reader family (auto: from --model)")
    ap.add_argument("--tool-mode", default="auto", choices=("auto", "native", "text"),
                    help="GUI prompt format: native tool calls (Qwen) or OpenHands in-context function calling (as InternVL / Idefics3 are served)")
    ap.add_argument("--max-dynamic-patch", type=int, default=6, help="InternVL tiles per image (= the serve config)")
    ap.add_argument("--longest-edge", type=int, default=1092, help="Idefics3 resize before cropping (= the serve config)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--budgets", default="4000,8000,16000")
    ap.add_argument("--p-full", type=float, default=0.25)
    ap.add_argument("--low-water", type=float, default=0.5)
    ap.add_argument("--eval-budget", type=int, default=8000)
    ap.add_argument("--full-text", action="store_true", help="Full+T: the note next to FULL history images too (deployment shows full images alone)")
    ap.add_argument("--adapter", default=None, help="LoRA weights to load (eval of a trained checkpoint, or resume)")
    ap.add_argument("--merge-out", default=None, help="write the merged HF checkpoint here at the end")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    t0 = time.time()
    fam_name = family_of(a.model) if a.family == "auto" else a.family
    fam = None
    if fam_name == "qwen3vl":
        proc = AutoProcessor.from_pretrained(a.model)
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        default_blocks = (23, 24, 25, 26)
    else:
        fam = make_family(fam_name, a.model, max_dynamic_patch=a.max_dynamic_patch, longest_edge=a.longest_edge)
        model, proc = fam.load()
        default_blocks = fam.default_blocks
        if hasattr(fam, "check_forward"):    # Kimi-VL: the family runs its own decoder forward; it must match the remote one
            ids = proc("Summarise: the Settings app shows Wi-Fi, Bluetooth and Display; Wi-Fi is off.",
                       add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
            diff = fam.check_forward(model, ids)
            print(f"family forward vs remote forward: max |logit diff| {diff:.4f}")
            (out / "forward_check.json").write_text(json.dumps({"max_abs_logit_diff": diff, "n_tokens": int(ids.shape[1])}))
            if not diff < 1.0:
                raise SystemExit(f"family decoder forward disagrees with the remote forward (max |logit diff| {diff})")
    tool_mode = a.tool_mode if a.tool_mode != "auto" else ("native" if fam is None else fam.tool_mode)
    blocks = tuple(int(x) for x in a.lora_blocks.split(",")) if a.lora_blocks else default_blocks
    params, report = [], {"trainable": 0}
    if a.cond in ("B", "C") or a.adapter:
        _, params = attach_vision_lora(model, blocks, r=a.rank, alpha=a.alpha, dropout=a.dropout,
                                       regex=fam.lora_regex(blocks) if fam is not None else None)
        report = trainable_report(model)
        if a.adapter:
            load_lora_state_dict(model, torch.load(a.adapter, map_location="cuda"))
    trainer = HistTrainer(model, proc, params if a.cond in ("B", "C") else [], lr=a.lr, full_text=a.full_text,
                          family=fam, tool_mode=tool_mode)
    eval_split = a.eval_split or ("val" if a.data == "slidevqa" else "dev")
    ev_recs = load_records(a, eval_split)
    points = eval_points(a, trainer, ev_recs)
    (out / "eval_points.json").write_text(json.dumps([{k: v for k, v in p.items() if k != "_rec"} for p in points], indent=1))
    log = open(out / "log.jsonl", "a")
    meta = {"event": "start", "args": vars(a), "family": fam_name, "tool_mode": tool_mode, "lora_blocks": list(blocks),
            "trainable": report, "n_eval_points": len(points), "load_s": time.time() - t0,
            "eval_state_summary": [S.summarize(p["comp"]) for p in points[:5]]}
    log.write(json.dumps(meta) + "\n"); log.flush(); print(json.dumps(meta)[:800])

    def do_eval(step):
        r = evaluate(trainer, points)
        log.write(json.dumps({"event": "eval", "step": step, **r}) + "\n"); log.flush()
        print(step, json.dumps(r))
        return r

    do_eval(0)
    if a.cond == "A":
        return
    train = load_records(a, a.train_split)
    rng_s, rng_c = random.Random(a.seed), random.Random(a.seed + 1)   # sample order shared by B and C; C's states
    pool = [(rec, t) for rec in train for t in rec.decision_points() if t >= 1 and (a.data == "slidevqa" or t <= a.max_t)]
    budgets = tuple(int(x) for x in a.budgets.split(","))
    ph = trainer.count_text(D.PLACEHOLDER)
    print(f"train records {len(train)}, decision points {len(pool)}")
    for step in range(1, a.steps + 1):
        rec, t = rng_s.choice(pool)
        if a.cond == "C":
            st = S.sample_state(D.history_items(rec, t, trainer.count_text, ph, family=fam), rng_c, budgets, a.p_full, a.low_water)
        else:
            st = {"levels": ["full"] * t, "kind": "full", "budget": None}
        try:
            r = trainer.step(rec, t, st["levels"])
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log.write(json.dumps({"event": "oom", "step": step, "record": rec.record_id, "t": t}) + "\n")
        else:
            log.write(json.dumps({"event": "train", "step": step, "record": rec.record_id, "t": t, "state": st["kind"],
                                  "budget": st.get("budget"), "levels": S.summarize(st["levels"]), **r,
                                  "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}) + "\n")
        # checkpoint/eval even when this step OOMed (InternVL B lost its final eval when step 2000 OOMed)
        if step % a.eval_every == 0 or step == a.steps:
            torch.save(lora_state_dict(model), out / "adapter.pt")
            torch.save(lora_state_dict(model), out / f"adapter_step{step}.pt")
            do_eval(step)
        log.flush()
    torch.save(lora_state_dict(model), out / "adapter.pt")
    if a.merge_out:
        n = merge_into_base(model)
        model.save_pretrained(a.merge_out)
        if fam is None:
            proc.save_pretrained(a.merge_out)
        else:
            fam.save_aux(a.merge_out)
        log.write(json.dumps({"event": "merged", "n_layers": n, "path": a.merge_out}) + "\n")
    log.close()


if __name__ == "__main__":
    main()
