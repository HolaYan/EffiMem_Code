"""OCR the SlideVQA pages used by svqa_signal.py (2026-10-20): the slides have no text layer, so the "text
record" of an old page is its OCR text (as GUI screens without XML). One JSON for all pages (scratch inode
quota): {deck: {page: [[text, [x0, y0, x1, y1], score], ...]}}. Runs in .venv-ocr (RapidOCR, CPU).

    .venv-ocr/bin/python experiments/svqa_ocr.py --n 200 --out data/ocr_cache/slidevqa_train_rapidocr.json

HF parquet pages (2026-10-21, the PVM's train / val questions, vagent/pvm/run_train.py --ocr): .venv-ocr has no
pyarrow, so the main venv first writes the page bytes of the questions run_train collects to one pickle, then
.venv-ocr OCRs from it:

    .venv/bin/python experiments/svqa_ocr.py --dump-hf train:1000,val:100 --pages-pkl /tmp/p.pkl
    .venv-ocr/bin/python experiments/svqa_ocr.py --pages-pkl /tmp/p.pkl --out data/ocr_cache/x.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.svqa_signal import load  # noqa: E402  (no torch needed at import time? see below)

_ENGINE = None
_THREADS = 2


def _init(threads: int):
    global _THREADS
    _THREADS = threads


def _ocr(path: str) -> list:
    global _ENGINE
    if _ENGINE is None:
        from vagent.memory.ocr_text import RapidOcrEngine
        # explicit thread counts: with the default (-1) every worker starts one thread per core and pins them
        # (onnxruntime affinity errors, 8 x 128 threads on 16 cores - the 2026-10-20 run timed out)
        _ENGINE = RapidOcrEngine(**{"EngineConfig.onnxruntime.intra_op_num_threads": _THREADS,
                                    "EngineConfig.onnxruntime.inter_op_num_threads": 1})
    return [l.to_list() for l in _ENGINE(path)]


def dump_hf(root: Path, spec: str, window: int, seed: int, out: str):
    """{(deck, page): bytes} of the questions run_train collects (split:n, train with --seed, val with seed 0)."""
    import pickle

    from vagent.pvm import data_slidevqa as sv
    pages = {}
    for part in spec.split(","):
        split, n = part.split(":")
        for q in sv.collect(root, split, int(n), window, seed=seed if split == "train" else 0):
            for j, b in enumerate(q.screenshots, 1):
                pages[(q.deck, j)] = b
        print(f"{split}: {len(pages)} pages so far", flush=True)
    pickle.dump(pages, open(out, "wb"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/SlideVQA")
    ap.add_argument("--split", default="train")
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2, help="onnxruntime threads per worker")
    ap.add_argument("--out", default="data/ocr_cache/slidevqa_train_rapidocr.json")
    ap.add_argument("--dump-hf", default=None, help="split:n,... - write the HF pages to --pages-pkl and exit")
    ap.add_argument("--pages-pkl", default=None, help="OCR the pages of this pickle (from --dump-hf)")
    a = ap.parse_args()
    if a.dump_hf:
        return dump_hf(Path(a.root), a.dump_hf, a.window, a.seed, a.pages_pkl)
    if a.pages_pkl:
        import pickle
        pages = pickle.load(open(a.pages_pkl, "rb"))
    else:
        pages = {}
        for q, ps in load(Path(a.root), a.split, a.window, a.n, a.seed):
            for j, p in enumerate(ps, 1):
                pages[(q["deck_name"], j)] = str(p)
    out: dict = {}
    if Path(a.out).exists():   # resume: keep pages already done
        out = json.load(open(a.out)).get("pages", {})
    keys = [k for k in sorted(pages) if str(k[1]) not in out.get(k[0], {})]
    print(f"{len(pages)} pages, {len(pages) - len(keys)} already done", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def save():
        tmp = Path(a.out).with_suffix(".tmp")
        json.dump({"meta": {"engine": "rapidocr", "n_pages": sum(map(len, out.values()))}, "pages": out}, open(tmp, "w"))
        tmp.replace(a.out)

    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.threads,)) as ex:
        for i, ((d, j), lines) in enumerate(zip(keys, ex.map(_ocr, [pages[k] for k in keys], chunksize=4)), 1):
            out.setdefault(d, {})[str(j)] = lines
            if i % 100 == 0 or i == len(keys):
                save()
                print(f"{i}/{len(keys)} pages, {time.time() - t0:.0f}s", flush=True)
    print(f"{sum(map(len, out.values()))} pages from {len(out)} decks -> {a.out}")


if __name__ == "__main__":
    main()
