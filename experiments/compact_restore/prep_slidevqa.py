"""Step 1 (v13): SlideVQA deck indices and splits (docs/compact-visual-memory-method.md §1, §3, §6).

Scans the HF parquet shards (NTT-hil-insight/SlideVQA: <root>/data/{train,val,test}-*.parquet), qualifies decks and
questions, and splits train into dev / train:
  * question level: evidence non-empty and every evidence page <= n - 2;
  * deck level: n > 2, every page present, every page's merged grid short side >= 16, >= 1 qualifying question;
  * dev = random.Random(51).sample(sorted(qualifying train decks), 60); the rest is train.
    The original run drew from an internal "unexposed" list (1,077 candidates -> 1,062 decks); that list is not
    available here, so the pool is every qualifying train deck (plan-v13 §4). --train-pool restricts it if a deck
    name list becomes available.
  * val (development): all qualifying val decks, or --n-val-decks sampled with --val-seed (the original used 80).
  * test: all qualifying test decks (original: 397 decks / 2,068 questions), run once at the end.

    python experiments/compact_restore/prep_slidevqa.py --root data/SlideVQA --out-dir data/k16r

Writes data/k16r/slidevqa_<split>_index.json (questions included; not for git) and configs/splits/slidevqa_k16r.json
(deck names and qa ids only, with counts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compact_restore.common import env_info  # noqa: E402
from vagent.k16r import data as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/SlideVQA")
    ap.add_argument("--out-dir", default="data/k16r")
    ap.add_argument("--splits-out", default="configs/splits/slidevqa_k16r.json")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--train-pool", default=None, help="optional file with one train deck name per line")
    ap.add_argument("--n-val-decks", type=int, default=0, help="0 = all qualifying val decks")
    ap.add_argument("--val-seed", type=int, default=0)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = {"meta": {**env_info(), "root": str(root), "dev_seed": D.DEV_SEED, "n_dev": D.DEV_DECKS,
                       "train_pool": a.train_pool, "n_val_decks": a.n_val_decks, "val_seed": a.val_seed}}
    for split in a.splits.split(","):
        shards = sorted(root.glob(f"data/{split}-*.parquet"))
        if not shards:
            raise SystemExit(f"no shards for {split} under {root}/data")
        print(f"[{split}] scanning {len(shards)} shards ...", flush=True)
        idx = D.scan_parquet(shards, root=root)
        raw_q = sum(len(d["questions"]) for d in idx.values())
        q = D.qualify(idx)
        if split == "train" and a.train_pool:
            pool = {l.strip() for l in open(a.train_pool) if l.strip()}
            q = {k: v for k, v in q.items() if k in pool}
        if split == "val" and a.n_val_decks:
            keep = set(random.Random(a.val_seed).sample(sorted(q), a.n_val_decks))
            q = {k: v for k, v in q.items() if k in keep}
        path = out / f"slidevqa_{split}_index.json"
        json.dump({"split": split, "decks": q}, open(path, "w"))
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        nq = sum(len(d["questions"]) for d in q.values())
        print(f"[{split}] {len(idx)} decks / {raw_q} questions scanned -> {len(q)} decks / {nq} questions qualify",
              flush=True)
        if split == "train":
            dev, train = D.dev_split(q)
            for name, decks in (("dev", dev), ("train", train)):
                splits[name] = {"decks": sorted(decks), "qa_ids": sorted(x["qa_id"] for d in decks for x in q[d]["questions"])}
                print(f"  {name}: {len(decks)} decks / {len(splits[name]['qa_ids'])} questions"
                      f"{'  (original: 60 / 261)' if name == 'dev' else '  (original: 1,002 / 4,624)'}")
            splits["meta"]["train_index"] = {"path": str(path), "sha256": sha}
        else:
            splits[split] = {"decks": sorted(q), "qa_ids": sorted(x["qa_id"] for d in q.values() for x in d["questions"])}
            splits["meta"][f"{split}_index"] = {"path": str(path), "sha256": sha}
    Path(a.splits_out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(splits, open(a.splits_out, "w"), indent=1)
    print(f"-> {a.splits_out}")


if __name__ == "__main__":
    main()
