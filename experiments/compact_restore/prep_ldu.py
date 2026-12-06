"""Step 1b (v13): build LongDocURL-FT (vagent/k16r/ldu.py) and its deck index.

    python experiments/compact_restore/prep_ldu.py --root data/LongDocURL --out-dir data/k16r

Reads <root>/LongDocURL_public_with_subtask_category.jsonl and <root>/documents/<doc_no>.pdf; writes
data/k16r/ldu_ft.parquet, data/k16r/ldu_ft_index.json and configs/splits/longdocurl_ft_k16r.json (names and ids only).
Check the printed counts against the original 397 windows / 1,167 questions / 264 documents; if they differ, try
--window-base 0 (the index base of start_end_idx) before anything else.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compact_restore.common import env_info  # noqa: E402
from vagent.k16r import data as D  # noqa: E402
from vagent.k16r import ldu  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/LongDocURL")
    ap.add_argument("--jsonl", default="LongDocURL_public_with_subtask_category.jsonl")
    ap.add_argument("--pdfs", default="documents")
    ap.add_argument("--out-dir", default="data/k16r")
    ap.add_argument("--splits-out", default="configs/splits/longdocurl_ft_k16r.json")
    ap.add_argument("--window-base", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out_dir)
    pq_path = out / "ldu_ft.parquet"
    stats = ldu.build(root / a.jsonl, root / a.pdfs, pq_path, base=a.window_base, limit=a.limit)
    idx = D.scan_parquet([pq_path], root=out, row_fn=ldu.ldu_row)
    q = D.qualify(idx)
    ipath = out / "ldu_ft_index.json"
    json.dump({"split": "ldu_ft", "decks": q}, open(ipath, "w"))
    splits = {"meta": {**env_info(), "stats": stats, "window_base": a.window_base,
                       "index": {"path": str(ipath), "sha256": hashlib.sha256(ipath.read_bytes()).hexdigest()}},
              "ldu_ft": {"decks": sorted(q), "qa_ids": sorted(x["qa_id"] for d in q.values() for x in d["questions"])}}
    Path(a.splits_out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(splits, open(a.splits_out, "w"), indent=1)
    print(f"{len(q)} windows / {len(splits['ldu_ft']['qa_ids'])} questions -> {ipath}")


if __name__ == "__main__":
    main()
