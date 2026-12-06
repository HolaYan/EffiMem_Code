"""BM25 over the retired pages of one deck (docs/compact-visual-memory-method.md §5.1; the bm25-1 selector and learned-1's
scalar feature).

query = the question; documents = the retired pages' OCR text (the distilled text the prompt shows; "" without
OCR). Tokens: re.findall("[a-z0-9]+", text.lower()). k1 = 1.5, b = 0.75, idf = log(1 + (n - df + 0.5) / (df + 0.5))
with n and df counted inside the deck; avgdl = 0 is replaced by 1. Ties go to the earlier page.
"""
from __future__ import annotations

import math
import re
from collections import Counter

K1, B = 1.5, 0.75
_TOK = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _TOK.findall((text or "").lower())


def scores(query: str, docs: list[str], k1: float = K1, b: float = B) -> list[float]:
    toks = [tokens(d) for d in docs]
    n = len(toks)
    if n == 0:
        return []
    lens = [len(t) for t in toks]
    avgdl = (sum(lens) / n) or 1.0
    tfs = [Counter(t) for t in toks]
    df = Counter()
    for t in toks:
        df.update(set(t))
    q = tokens(query)
    out = []
    for tf, dl in zip(tfs, lens):
        s = 0.0
        for w in q:
            f = tf.get(w, 0)
            if not f:
                continue
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
        out.append(s)
    return out


def top1(values: list[float]) -> int:
    """Index of the maximum; ties -> the earliest page."""
    best, bi = None, 0
    for i, v in enumerate(values):
        if best is None or v > best:
            best, bi = v, i
    return bi


def normalized(values: list[float]) -> list[float]:
    """Divided by the deck maximum (by 1 when the maximum is 0)."""
    m = max(values) if values else 0.0
    m = m if m != 0 else 1.0
    return [v / m for v in values]
