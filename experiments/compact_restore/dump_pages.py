"""Step 2a (v13): page bytes of every deck in an index -> one pickle {(deck, page 1-based): bytes}, for the OCR venv
(.venv-ocr has RapidOCR but no pyarrow). Then OCR with the existing script:

    .venv/bin/python experiments/compact_restore/dump_pages.py --index data/k16r/slidevqa_train_index.json --root data/SlideVQA \
        --out /scratch/$USER/tmp/svqa_train_pages.pkl
    .venv-ocr/bin/python experiments/svqa_ocr.py --pages-pkl /scratch/$USER/tmp/svqa_train_pages.pkl \
        --out data/ocr_cache/k16r_slidevqa_train_rapidocr.json

The OCR cache keeps RapidOCR's raw lines (text, box, score); filtering (score >= 0.5), reading order, de-duplication
and the 4000-character cap happen at prompt time (vagent/k16r/data.page_texts). Record the RapidOCR version
(pip show rapidocr in .venv-ocr) next to the cache.
Only retired pages carry text, but all pages are dumped (cheap, and the cache stays reusable).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vagent.k16r import data as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="comma-separated index json files")
    ap.add_argument("--root", default=None, help="parquet root the index paths are relative to")
    ap.add_argument("--decks", default=None, help="optional file of deck names to restrict to")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keep = {l.strip() for l in open(a.decks)} if a.decks else None
    pages = {}
    for ix in a.index.split(","):
        store = D.DeckStore(ix, root=a.root)
        for k, name in enumerate(sorted(store.names())):
            if keep is not None and name not in keep:
                continue
            for j, b in enumerate(store.get(name).pages, 1):
                pages[(name, j)] = b
            if (k + 1) % 100 == 0:
                print(f"{ix}: {k + 1} decks, {len(pages)} pages", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(pages, open(a.out, "wb"))
    print(f"{len(pages)} pages -> {a.out}")


if __name__ == "__main__":
    main()
