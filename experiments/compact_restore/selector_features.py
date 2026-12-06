"""Step 4a (v13): learned-1 features (docs/compact-visual-memory-method.md §5.1).

For every question: one forward of the frozen reader over the k16 prompt (no target), decoder outputs at 0-based
blocks round(f * 36) - 1 for f in (0.5, 0.75) = 17, 26; per retired page the mean of its 16 image tokens'
hidden states + the following <|vision_end|> state (fp16, d_in = 16384); plus BM25 / deck max and j / max(n_ret-1, 1).
Order: dev decks first, then train decks in random.Random(52) order (no wall-clock cap; the original run finished
all 1,062 decks in 3,764 s, under its 10,800 s cap). Evaluation splits (val / test / LongDocURL-FT) use --split with
their own index.

    python experiments/compact_restore/selector_features.py --part train+dev --out runs/v13/selector_feats   # training data
    python experiments/compact_restore/selector_features.py --part test --index data/k16r/slidevqa_test_index.json --out ...

Writes <out>/<part>.pt: a list of {qa_id, deck, cluster, feats [n_ret, 16384] fp16, scalars [n_ret, 2], gold
(0-based retired evidence), bm25_top1} plus extraction.json (counts, seconds, layers).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compact_restore.common import deck_order, env_info, load_reader  # noqa: E402


def question_features(reader, deck, pages, k16, texts, q, layers):
    from vagent.k16r import bm25
    from vagent.k16r import selector as S
    from vagent.k16r.pooling import K_GRID
    n = deck.n
    retired = deck.retired
    feats = [k16[j] for j in retired] + [pages[j].feats for j in deck.window]
    grids = [K_GRID] * len(retired) + [pages[j].grid for j in deck.window]
    inp = reader.build(q.question, texts, feats, grids)
    hid = reader.hidden(inp, layers)
    pf = S.page_features(hid, inp.spans, retired, inp.input_ids[0], reader.vision_end_id).cpu()
    bs = bm25.scores(q.question, [texts.get(j, "") for j in retired])
    sc = S.scalars(bm25.normalized(bs), len(retired))
    return {"qa_id": q.qa_id, "deck": deck.name, "cluster": deck.cluster, "feats": pf, "scalars": sc,
            "gold": [p - 1 for p in q.evidence if p - 1 in retired], "bm25_top1": bm25.top1(bs), "n": n,
            "evidence": q.evidence}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, help="train+dev (selector training data) | any name for an eval split")
    ap.add_argument("--index", default="data/k16r/slidevqa_train_index.json")
    ap.add_argument("--root", default="data/SlideVQA")
    ap.add_argument("--splits", default="configs/splits/slidevqa_k16r.json")
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=52)
    ap.add_argument("--max-decks", type=int, default=None, help="smoke tests only")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch

    from vagent.k16r import data as D
    from vagent.k16r import selector as S
    from vagent.k16r.pooling import pool_k16
    store = D.DeckStore(a.index, root=a.root)
    ocr = D.load_ocr(a.ocr)
    if a.part == "train+dev":
        sp = json.load(open(a.splits))
        order = [(d, "dev") for d in sorted(sp["dev"]["decks"])] + [(d, "train") for d in deck_order(sp["train"]["decks"], a.seed)]
    else:
        order = [(d, a.part) for d in sorted(store.names())]
    if a.max_decks:
        order = order[:a.max_decks]
    reader, _ = load_reader(a.model, a.device)
    layers = S.layer_ids(reader.n_layers())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    t0 = time.time()
    for k, (name, part) in enumerate(order):
        deck = store.get(name)
        with torch.no_grad():
            pages = reader.encode_pages(deck.pages)
            k16 = {j: pool_k16(pages[j].feats, pages[j].grid) for j in deck.retired}
        texts = D.page_texts(ocr, deck.name, deck.n)
        for q in deck.questions:
            r = question_features(reader, deck, pages, k16, texts, q, layers)
            rows.setdefault(part, []).append(r)
        if (k + 1) % 20 == 0:
            print(f"{k + 1}/{len(order)} decks, {time.time() - t0:.0f}s", flush=True)
    for part, rs in rows.items():
        torch.save(rs, out / f"{part}.pt")
    info = {"env": env_info(), "layers": layers, "seconds": round(time.time() - t0, 1), "n_decks": len(order),
            "counts": {p: len(rs) for p, rs in rows.items()}, "args": vars(a)}
    json.dump(info, open(out / f"extraction_{a.part}.json", "w"), indent=1)
    print(json.dumps(info["counts"]), info["seconds"], "s")


if __name__ == "__main__":
    main()
