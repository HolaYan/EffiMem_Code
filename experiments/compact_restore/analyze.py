"""Step 7 (v13): tables tr-svqa / tr-ldu / tr-sup and the pre-registered checks R1-R4 (plan-v13 §2).

    python experiments/compact_restore/analyze.py --svqa runs/v13/eval/svqa_test/rows.jsonl --ldu runs/v13/eval/ldu/rows.jsonl \
        [--vllm-svqa runs/v13/vllm/svqa_test/summary.json --vllm-ldu ...] --out runs/v13/analysis

Quality: SlideVQA EM (and F1) in %, LongDocURL-FT MMLongBench-Doc score (x100) and EM. Every difference has a paired
95% CI (10,000 resamples, seed 0; clusters: deck / doc_no). Efficiency columns (resident KV, uncached work U, time,
ratios to full) come from measure_vllm.py summaries when given. Writes tables.md and summary.json (only aggregate
numbers: safe to commit).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compact_restore.common import read_jsonl  # noqa: E402
from vagent.k16r import metrics as M  # noqa: E402

SVQA_ROWS = ["full", "k16", "k16r", "bm25-1", "colqwen-1", "learned-1", "learned-1+k16r", "colqwen-1+k16r"]
LDU_ROWS = ["full", "k16", "k16r", "bm25-1", "learned-1", "colqwen-1", "oracle-1", "learned-1+k16r", "colqwen-1+k16r"]
SUP_ROWS = [("learned-1+k16r", None), ("learned-1+k16r-kl", "full"), ("k16r-kl", "k16"), ("learned-1+k16r-o", "full"),
            ("full-r", "full")]


def load(path, key):
    rows = read_jsonl(path)
    by = defaultdict(dict)
    clusters, words, nll = {}, defaultdict(dict), defaultdict(dict)
    for r in rows:
        by[r["cond"]][r["qa_id"]] = 100.0 * r[key] if key == "em" else r[key]
        clusters[r["qa_id"]] = r["cluster"]
        words[r["cond"]][r["qa_id"]] = r["pred_words"]
        if r.get("gold_nll") is not None:
            nll[r["cond"]][r["qa_id"]] = r["gold_nll"]
    return by, clusters, words, nll


def mean(d: dict):
    return sum(d.values()) / len(d) if d else None


def fmt_ci(c):
    return f"{c['diff']:+.2f} [{c['lo']:.2f}, {c['hi']:.2f}]" if c else "--"


def table(by, clusters, words, nll, conds, ref="full", extra_metric=None, eff=None):
    lines, out = [], {}
    hdr = "| condition | score | Δ vs full [95% CI] | " + ("F1 | " if extra_metric else "") + \
          "gold NLL | answer words | KV | U | Time |"
    lines += [hdr, "|---" * (hdr.count("|") - 1) + "|"]
    for c in conds:
        if c not in by:
            lines.append(f"| {c} | (not run) |")
            continue
        d = M.contrast(by[c], by[ref], clusters) if c != ref and ref in by else None
        e = (eff or {}).get(c, {})
        row = {"score": mean(by[c]), "vs_full": d, "gold_nll": mean(nll.get(c, {})), "answer_words": mean(words[c]),
               "n": len(by[c]), **({"f1": mean(extra_metric[c])} if extra_metric and c in extra_metric else {}),
               "eff": e}
        out[c] = row
        f1 = f"{row['f1'] * 100:.2f} | " if extra_metric and "f1" in row else ("-- | " if extra_metric else "")
        r = lambda k: f"{e[k]:.2f}" if e.get(k) is not None else "--"  # noqa: E731
        lines.append(f"| {c} | {row['score']:.2f} | {fmt_ci(d)} | {f1}{row['gold_nll'] or float('nan'):.2f} | "
                     f"{row['answer_words']:.2f} | {r('kv_ratio')} | {r('u_ratio')} | {r('time_ratio')} |")
    return lines, out


def contrasts(by, clusters, pairs):
    lines, out = [], {}
    for a, b in pairs:
        if a in by and b in by:
            c = M.contrast(by[a], by[b], clusters)
            out[f"{a} - {b}"] = c
            lines.append(f"| {a} − {b} | {fmt_ci(c)} | {c['n']} |")
    return lines, out


def interactions(by, clusters):
    out, lines = {}, []
    for sel in ("colqwen", "learned"):
        k = [f"{sel}-1+k16r", f"{sel}-1", "k16r", "k16"]
        if all(x in by for x in k):
            c = M.interaction(by[k[0]], by[k[1]], by[k[2]], by[k[3]], clusters)
            out[sel] = c
            lines.append(f"| interaction ({sel}): ({k[0]} − {k[1]}) − (k16r − k16) | {fmt_ci(c)} | {c['n']} |")
    return lines, out


def checks(sv, ld, eff_sv, eff_ld, delta_sv=2.0, delta_ld=2.0) -> dict:
    """Pre-registered R1-R4 (plan-v13 §2.1)."""
    def g(d, k):
        return d.get(k) if d else None
    r = {}
    c = g(sv, "k16r - k16")
    l = g(ld, "k16r - k16")
    r["R1"] = {"pass": bool(c and c["lo"] > 0 and (l is None or l["diff"] > 0)), "svqa": c, "ldu": l}
    c = g(sv, "colqwen-1+k16r - full")
    l = g(ld, "colqwen-1+k16r - full")
    eff_ok = None
    if eff_sv and "colqwen-1+k16r" in eff_sv:
        e = eff_sv["colqwen-1+k16r"]
        eff_ok = (e.get("kv_ratio") or 9) < 1 and (e.get("u_ratio") or 9) < 1
    r["R2"] = {"pass": bool(c and c["lo"] > -delta_sv and (l is None or l["lo"] > -delta_ld)) and eff_ok is not False,
               "svqa": c, "ldu": l, "efficiency_lower": eff_ok,
               "note": "efficiency part pending until measure_vllm summaries are given" if eff_ok is None else None}
    c = g(sv, "k16r-kl - k16")
    r["R3"] = {"pass": bool(c and c["diff"] <= 0), "svqa": c}
    c = g(sv, "learned-1+k16r - full-r")
    r["R4"] = {"pass": bool(c and c["lo"] > 0), "svqa": c}
    c = g(sv, "colqwen-1+k16r - full")
    r["extra_exceeds_full"] = {"svqa": bool(c and c["lo"] > 0), "ldu": bool(g(ld, "colqwen-1+k16r - full") and
                                                                            ld["colqwen-1+k16r - full"]["lo"] > 0)}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svqa")
    ap.add_argument("--ldu")
    ap.add_argument("--vllm-svqa")
    ap.add_argument("--vllm-ldu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md, summary = [], {}
    eff_sv = json.load(open(a.vllm_svqa))["conditions"] if a.vllm_svqa else None
    eff_ld = json.load(open(a.vllm_ldu))["conditions"] if a.vllm_ldu else None
    sv_c = ld_c = None
    if a.svqa:
        by, cl, w, nll = load(a.svqa, "em")
        f1, _, _, _ = load(a.svqa, "f1")
        lines, rows = table(by, cl, w, nll, SVQA_ROWS, extra_metric=f1, eff=eff_sv)
        pairs = [("k16r", "k16"), ("learned-1", "bm25-1"), ("learned-1", "colqwen-1"), ("learned-1+k16r", "learned-1"),
                 ("colqwen-1+k16r", "learned-1+k16r"), ("colqwen-1+k16r", "full"), ("learned-1+k16r", "full"),
                 ("learned-1+k16r", "full-r"), ("learned-1+k16r", "learned-1+k16r-kl"), ("k16r-kl", "k16")]
        cl_lines, sv_c = contrasts(by, cl, pairs)
        it_lines, it = interactions(by, cl)
        md += ["## Tab. tr-svqa (SlideVQA test, EM %)", *lines, "", "| contrast | Δ [95% CI] | n |", "|---|---|---|",
               *cl_lines, *it_lines, ""]
        sup_lines = ["## Tab. tr-sup (SlideVQA test)", "| condition | EM | Δ [95% CI] | vs |", "|---|---|---|---|"]
        for c, ref in SUP_ROWS:
            if c in by:
                d = M.contrast(by[c], by[ref], cl) if ref and ref in by else None
                sup_lines.append(f"| {c} | {mean(by[c]):.2f} | {fmt_ci(d)} | {ref or 'reference'} |")
        md += sup_lines + [""]
        summary["svqa"] = {"rows": rows, "contrasts": sv_c, "interaction": it}
    if a.ldu:
        by, cl, w, nll = load(a.ldu, "score")
        em, _, _, _ = load(a.ldu, "em")
        lines, rows = table(by, cl, w, nll, LDU_ROWS, eff=eff_ld)
        pairs = [("k16r", "k16"), ("learned-1", "bm25-1"), ("colqwen-1", "bm25-1"), ("learned-1+k16r", "learned-1"),
                 ("colqwen-1+k16r", "full"), ("k16r-o", "k16r")]
        cl_lines, ld_c = contrasts(by, cl, pairs)
        it_lines, it = interactions(by, cl)
        md += ["## Tab. tr-ldu (LongDocURL-FT, score x100)", *lines, "",
               "| EM % | " + " | ".join(f"{c}: {mean(em[c]):.2f}" for c in LDU_ROWS if c in em) + " |", "",
               "| contrast | Δ [95% CI] | n |", "|---|---|---|", *cl_lines, *it_lines, ""]
        summary["ldu"] = {"rows": rows, "contrasts": ld_c, "interaction": it}
    summary["checks"] = checks(sv_c or {}, ld_c or {}, eff_sv, eff_ld)
    md += ["## Pre-registered checks (plan-v13 §2.1)"] + \
          [f"- {k}: {'PASS' if v.get('pass') else ('n/a' if 'pass' not in v else 'FAIL')}  {json.dumps({kk: vv for kk, vv in v.items() if kk != 'pass'})}"
           for k, v in summary["checks"].items()]
    (out / "tables.md").write_text("\n".join(md) + "\n")
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
