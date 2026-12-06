"""PVM training run.

    python -m vagent.pvm.run_train --out runs_pvm/<name> --n-train 50 --steps 400 [--eval-every 50]

Train: AndroidControl train split (first --n-train episodes with >= window+1 retired screens possible),
one legal compression state per sample. Eval: AndroidControl validation split, fixed samples, frozen
reader NLL of the reference action under
  drop    retired screens removed (k = 0, empty text) - what memory has to beat
  k=8/16/32/64   retired screens as PVM memories, all at that budget
  full    retired screens kept as real images - upper bound
--data slidevqa (2026-10-20): SlideVQA HF parquet (vagent/pvm/data_slidevqa.py), train split for training, val for
evaluation; retired = pages before the recent window, target = the answer.
--ocr (2026-10-21, slidevqa): retired pages carry their OCR text in every condition (drop = text only, k=* = text
+ memory), and eval adds thumb64 = text + a 64-token thumbnail per retired page (the same-budget baseline).
Written: <out>/log.jsonl (train loss per step, eval per --eval-every), <out>/encoder.pt.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import time
from pathlib import Path

import torch

from vagent.pvm.data_androidcontrol import iter_episodes, make_samples
from vagent.pvm.encoder import LEVELS, PVMEncoder
from vagent.pvm.train import PVMTrainer, build_messages  # noqa: F401


def load_split(root: Path, name: str) -> set:
    return set(json.load(open(root / "splits.json"))[name])


def collect(root: Path, ids: set, n: int, window: int, min_len: int) -> list:
    eps = []
    for ep in iter_episodes(sorted(root.glob("android_control-*")), ids):
        if len(ep.actions) >= max(min_len, window + 2):
            eps.append(ep)
            if len(eps) >= n:
                break
    return eps


def eval_set(eps, window, per_episode, seed=0, make=make_samples):
    rng = random.Random(seed)
    out = []
    for ep in eps:
        for s in make(ep, window=window, per_episode=per_episode, rng=rng):
            out.append((ep, s))
    return out


@torch.no_grad()
def evaluate(tr: PVMTrainer, samples, content_pass: bool = True, texts=None, thumb: bool = False) -> dict:
    """NLL of the reference action, whole tool call and values only (content). k=*_other: CONTROL - memories
    encoded from another episode's screens; if they score like k=*, the gain is a soft-prompt effect."""
    tr.enc.eval()
    texts = texts or (lambda ep: None)
    res = {}
    other = [samples[(i + len(samples) // 2) % len(samples)][0] for i in range(len(samples))]
    for content in ((False, True) if content_pass else (False,)):   # documents: the answer is all content
        sfx = "_content" if content else ""
        conds = {"drop": (0, False), **{f"k={k}": (k, False) for k in LEVELS}, "k=16_other": (16, True),
                 "k=64_other": (64, True)}
        for name, (k, swap) in conds.items():
            ls = [float(tr.loss(ep, {**s, "ks": [k] * len(s["retired"])}, texts(ep), mem_ep=other[i] if swap else None,
                                content_only=content)) for i, (ep, s) in enumerate(samples)]
            res[name + sfx] = sum(ls) / len(ls)
        if thumb:
            ls = [float(tr.loss(ep, {**s, "ks": [0] * len(s["retired"]), "thumb": 64}, texts(ep), content_only=content))
                  for ep, s in samples]
            res["thumb64" + sfx] = sum(ls) / len(ls)
        ls = [float(tr.loss(ep, {**s, "retired": [], "recent": list(range(s["t"])), "ks": []}, texts(ep),
                            content_only=content))
              for ep, s in samples]
        res["full" + sfx] = sum(ls) / len(ls)
    return res


def calibrate_scale(tr: PVMTrainer, ep) -> float:
    """Set the encoder's output scale so memories start at the size of real visual features."""
    pv, grid = tr._pixels([ep.screenshots[0]])
    from vagent.pvm.reader import real_features
    base, deep = real_features(tr.reader, pv, grid)[0]
    real = torch.cat([base] + list(deep), -1).float()
    with torch.no_grad():
        z = tr.enc(real[None])
        s = float(real.std() / (z.std() / tr.enc.out_scale))
        tr.enc.out_scale.fill_(s)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=("androidcontrol", "slidevqa"), default="androidcontrol")
    ap.add_argument("--root", default=None, help="default: data/AndroidControl or data/SlideVQA/hf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n-train", type=int, default=50)
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--min-len", type=int, default=8, help="episodes with at least this many steps")
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", default=None, help="path to encoder.pt: evaluate it and exit")
    ap.add_argument("--prompt-len", type=int, default=16, help="shared learned prompt in every condition (0 = off)")
    ap.add_argument("--p-drop", type=float, default=0.2, help="share of training steps with all old screens removed")
    ap.add_argument("--p-full", type=float, default=0.2, help="share of training steps with all old screens kept")
    ap.add_argument("--content-only", action="store_true", help="train on the action values' tokens only")
    ap.add_argument("--ocr", default=None, help="slidevqa: OCR cache (experiments/svqa_ocr.py) = retired pages' text")
    ap.add_argument("--max-chars", type=int, default=2000, help="cap of a page's text (as svqa_signal.py)")
    ap.add_argument("--max-t", type=int, default=12, help="training samples only at decision steps t <= max_t: with"
                    " all screenshots kept ('full' condition) a step-40 sample is ~40K tokens and ran out of memory"
                    " on an 80 GB H100 (G2 v2, step 52)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    reader = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda").eval()
    reader.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    reader.config.use_cache = False
    enc = PVMEncoder().to("cuda")
    tr = PVMTrainer(reader, proc, enc, lr=a.lr, device="cuda", dtype=torch.bfloat16, prompt_len=a.prompt_len)
    t0 = time.time()
    if a.data == "slidevqa":   # one sample per question (the answer after the last page); val for evaluation
        from vagent.pvm import data_slidevqa as sv
        root = Path(a.root or "data/SlideVQA/hf")
        make = sv.make_samples
        train = sv.collect(root, "train", a.n_train, a.window, seed=a.seed)
        val = sv.collect(root, "val", a.n_eval, a.window, seed=0)
        ev = eval_set(val, a.window, per_episode=1, make=make)
        ocr = json.load(open(a.ocr))["pages"] if a.ocr else None
        cache = {}
        def texts(ep):   # all pages' text; messages() shows it for retired pages only
            if ocr is None:
                return None
            if ep.qa_id not in cache:
                cache[ep.qa_id] = sv.page_texts(ocr, ep, len(ep.screenshots), a.max_chars)
            return cache[ep.qa_id]
        ekw = {"content_pass": False, "texts": texts, "thumb": True}
    else:
        root = Path(a.root or "data/AndroidControl")
        make = make_samples
        train = collect(root, load_split(root, "train"), a.n_train, a.window, a.min_len)
        val = collect(root, load_split(root, "validation"), a.n_eval, a.window, a.min_len)
        ev = eval_set(val, a.window, per_episode=2)
        texts, ekw = (lambda ep: None), {}
    if a.eval_only:
        ck = torch.load(a.eval_only, map_location="cuda")
        if isinstance(ck, dict) and "encoder" in ck:
            enc.load_state_dict(ck["encoder"])
            if ck.get("prompt") is not None and tr.prompt is not None:
                tr.prompt.data.copy_(ck["prompt"])
        else:
            enc.load_state_dict(ck)
        r = evaluate(tr, ev, **ekw)
        (out / "eval_only.json").write_text(json.dumps({"ckpt": a.eval_only, **r}, indent=1))
        print(json.dumps(r, indent=1))
        return
    scale = calibrate_scale(tr, train[0])
    log = open(out / "log.jsonl", "a")
    meta = {"event": "start", "args": vars(a), "n_train_eps": len(train), "n_eval_samples": len(ev),
            "out_scale": scale, "load_s": time.time() - t0,
            "encoder_params": sum(p.numel() for p in enc.parameters())}
    log.write(json.dumps(meta) + "\n"); log.flush(); print(meta)
    log.write(json.dumps({"event": "eval", "step": 0, **evaluate(tr, ev, **ekw)}) + "\n"); log.flush()
    def save(path):
        torch.save({"encoder": enc.state_dict(), "prompt": tr.prompt.detach() if tr.prompt is not None else None}, path)
    rng = random.Random(a.seed)
    pool = [(ep, s) for ep in train for s in make(ep, window=a.window, per_episode=4, rng=rng)
            if a.data == "slidevqa" or s["t"] <= a.max_t]
    for step in range(1, a.steps + 1):
        ep, s = rng.choice(pool)
        u = rng.random()   # the shared prompt must serve every condition, not only memories
        if u < a.p_drop:
            s, cond = {**s, "ks": [0] * len(s["retired"])}, "drop"
        elif u < a.p_drop + a.p_full:
            s, cond = {**s, "retired": [], "recent": list(range(s["t"])), "ks": []}, "full"
        else:
            s, cond = {**s, "ks": sorted(rng.choice((0, 8, 16, 32, 64)) for _ in s["retired"])}, "mem"
        t1 = time.time()
        loss = tr.step(ep, s, texts(ep), content_only=a.content_only)
        log.write(json.dumps({"event": "train", "step": step, "cond": cond, "loss": loss, "s": time.time() - t1,
                              "t": s["t"], "n_retired": len(s["retired"]),
                              "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}) + "\n")
        if step % a.eval_every == 0 or step == a.steps:
            r = evaluate(tr, ev, **ekw)
            log.write(json.dumps({"event": "eval", "step": step, **r}) + "\n")
            print(step, r)
            save(out / "encoder.pt")
            save(out / f"encoder_step{step}.pt")
        log.flush()
    save(out / "encoder.pt")


if __name__ == "__main__":
    main()
