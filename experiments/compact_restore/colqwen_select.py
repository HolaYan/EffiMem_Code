"""Step 4c (v13): ColQwen2-1 choices (docs/compact-visual-memory-method.md §5.2).

Model vidore/colqwen2-v1.0-hf at revision ddc07d2317c80f75fc742b7362ee9ad1912908f9, transformers
ColQwen2ForRetrieval, bf16, default processor settings (128-d multi-vectors). Query = the question text; candidates =
the deck's retired page images; MaxSim score; top-1, ties to the earlier page. Runs as its own process; its time and
memory are recorded here and added to the condition's cost in the analysis (plan-v13 §4: counted, not hidden).

    python experiments/compact_restore/colqwen_select.py --index data/k16r/slidevqa_test_index.json --root data/SlideVQA \
        --out runs/v13/choices/colqwen_test.json

Writes {"choices": {qa_id: page}, "cost": {qa_id: {"encode_s": deck encode seconds / n_q, "query_s"}}, "peak_gb", ...}.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compact_restore.common import Timer, env_info  # noqa: E402

MODEL, REVISION = "vidore/colqwen2-v1.0-hf", "ddc07d2317c80f75fc742b7362ee9ad1912908f9"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--root", default="data/SlideVQA")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-decks", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    from PIL import Image
    from transformers import ColQwen2ForRetrieval, ColQwen2Processor

    from vagent.k16r import bm25, data as D
    model = ColQwen2ForRetrieval.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).to(a.device).eval()
    proc = ColQwen2Processor.from_pretrained(MODEL, revision=REVISION)
    store = D.DeckStore(a.index, root=a.root)
    names = sorted(store.names())[:a.max_decks] if a.max_decks else sorted(store.names())
    choices, cost = {}, {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_all = time.time()
    for k, name in enumerate(names):
        deck = store.get(name)
        imgs = [Image.open(io.BytesIO(deck.pages[j])).convert("RGB") for j in deck.retired]
        with Timer() as te, torch.no_grad():
            embs = []
            for s in range(0, len(imgs), a.batch):
                bi = proc(images=imgs[s:s + a.batch], return_tensors="pt").to(a.device)
                embs += list(model(**bi).embeddings)
        for q in deck.questions:
            with Timer() as tq, torch.no_grad():
                qi = proc(text=[q.question], return_tensors="pt").to(a.device)
                qe = model(**qi).embeddings
                sc = proc.score_retrieval(qe, embs)[0].float().tolist()
            choices[q.qa_id] = bm25.top1(sc)
            cost[q.qa_id] = {"encode_s": te.s / len(deck.questions), "query_s": tq.s}
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(names)} decks, {time.time() - t_all:.0f}s", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"selector": "colqwen", "model": MODEL, "revision": REVISION, "choices": choices, "cost": cost,
               "peak_gb": peak, "env": env_info(), "seconds": round(time.time() - t_all, 1)}, open(a.out, "w"))
    print(f"{len(choices)} choices -> {a.out}; peak {peak} GB")


if __name__ == "__main__":
    main()
