"""Scores and statistics (docs/compact-visual-memory-method.md §6 "Metrics and statistics").

SlideVQA: EM / token-level F1 after lower-casing, removing punctuation and the articles a/an/the, collapsing
whitespace (identical to vagent.datasets.slidevqa.em_f1; duplicated here so this package does not import the agent
harness).
LongDocURL-FT: MMLongBench-Doc's eval_score(gold, pred, fmt) x 100 (third_party/MMLongBench-Doc, or
VAGENT_MMLONGBENCH_DOC_DIR). Empty output -> 0, scorer exception -> 0; List golds are passed as repr(list);
String -> Str, Float -> Float, List -> List, Integer -> int_format(gold) (Int if int() works, else Float if it parses
as a number, else Str; = vagent.datasets.longdocurl.int_format). LDU EM joins a List gold with ", ".
Bootstrap: paired, 10,000 resamples, seed 0, clusters resampled with replacement (SlideVQA: deck; LDU: doc_no);
the statistic is the mean of the per-question differences over the resampled clusters.
"""
from __future__ import annotations

import re
import string
from collections import Counter

import numpy as np

_PUNCT = set(string.punctuation)


def _norm(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_f1(pred: str, gold: str) -> tuple[float, float]:
    p, g = _norm(pred), _norm(gold)
    em = float(p == g)
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    ns = sum(common.values())
    if ns == 0:
        return em, 0.0
    prec, rec = ns / len(pt), ns / len(gt)
    return em, 2 * prec * rec / (prec + rec)


FORMATS = {"String": "Str", "Integer": "Int", "Float": "Float", "List": "List"}


def _mmlb():
    from vagent.eval.third_party import mmlb
    return mmlb()


def int_format(a) -> str:
    try:
        int(a)
        return "Int"
    except (TypeError, ValueError):
        pass
    try:
        float(_mmlb().score.get_clean_string(str(a)).replace(",", ""))
        return "Float"
    except (TypeError, ValueError):
        return "Str"


def ldu_gold(answer, answer_format: str) -> tuple[str, str]:
    """(gold string for eval_score, scorer format)."""
    if isinstance(answer, list):
        return repr(answer), "List"
    fmt = FORMATS.get(str(answer_format), "Str")
    if fmt == "Int":
        fmt = int_format(answer)
    return str(answer), fmt


def ldu_score(pred: str, answer, answer_format: str) -> float:
    if not (pred or "").strip():
        return 0.0
    scorer = _mmlb().score            # a missing scorer is an error, never a silent 0
    gold, fmt = ldu_gold(answer, answer_format)
    try:
        return 100.0 * float(scorer.eval_score(gold, pred.strip(), fmt))
    except Exception:
        return 0.0


def ldu_em(pred: str, answer) -> float:
    gold = ", ".join(str(x) for x in answer) if isinstance(answer, list) else str(answer)
    return em_f1(pred, gold)[0]


def paired_bootstrap(diffs, clusters, n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """(mean diff, 2.5%, 97.5%) of the mean per-question difference, resampling clusters with replacement."""
    diffs = np.asarray(diffs, dtype=float)
    keys, inv = np.unique(np.asarray(clusters, dtype=object).astype(str), return_inverse=True)
    sums = np.bincount(inv, weights=diffs, minlength=len(keys))
    cnts = np.bincount(inv, minlength=len(keys)).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n, len(keys)))
    boot = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def contrast(a: dict, b: dict, clusters: dict, n: int = 10000, seed: int = 0) -> dict:
    """a, b: {qid: score}; paired over the shared questions."""
    ids = sorted(set(a) & set(b))
    d = [a[i] - b[i] for i in ids]
    m, lo, hi = paired_bootstrap(d, [clusters[i] for i in ids], n, seed)
    return {"n": len(ids), "diff": m, "lo": lo, "hi": hi}


def interaction(r_k: dict, r: dict, k: dict, base: dict, clusters: dict, n: int = 10000, seed: int = 0) -> dict:
    """(restore + k16R - restore) - (k16R - k16), paired per question."""
    ids = sorted(set(r_k) & set(r) & set(k) & set(base))
    d = [(r_k[i] - r[i]) - (k[i] - base[i]) for i in ids]
    m, lo, hi = paired_bootstrap(d, [clusters[i] for i in ids], n, seed)
    return {"n": len(ids), "diff": m, "lo": lo, "hi": hi}
