"""E0.2 (v13): HF vs vLLM parity on the same questions and conditions (plan-v13 §5 E0.2: switch quality to vLLM only
if answers agree on >= 95%).

    python experiments/compact_restore/compare_preds.py --hf runs/v13/eval/svqa_val/rows.jsonl --vllm runs/v13/vllm/svqa_val/rows.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compact_restore.common import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--threshold", type=float, default=0.95)
    a = ap.parse_args()
    hf = {(r["cond"], r["qa_id"]): r for r in read_jsonl(a.hf)}
    vl = {(r["cond"], r["qa_id"]): r for r in read_jsonl(a.vllm)}
    by = defaultdict(lambda: [0, 0, 0.0, 0.0])
    for k in sorted(set(hf) & set(vl)):
        s = by[k[0]]
        s[0] += 1
        s[1] += hf[k]["pred"].strip() == vl[k]["pred"].strip()
        key = "em" if "f1" in hf[k] else "score"
        s[2] += hf[k][key]
        s[3] += vl[k][key]
    out = {c: {"n": n, "exact_agreement": m / n, "hf_quality": q1 / n, "vllm_quality": q2 / n}
           for c, (n, m, q1, q2) in by.items()}
    ok = all(v["exact_agreement"] >= a.threshold for v in out.values()) and bool(out)
    print(json.dumps(out, indent=1))
    print(f"parity {'OK' if ok else 'NOT OK'} at threshold {a.threshold}: "
          f"{'quality may come from vLLM' if ok else 'report quality from HF, efficiency from vLLM'}")


if __name__ == "__main__":
    main()
