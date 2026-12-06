"""Serving-cost profile g_xi (v11, 2026-10-29; paper §3.5 "Shared rewrite and serving cost").

One call's wall time is modelled as a prefill part that grows with the uncached prompt tokens U (attention over the
whole prompt L makes it super-linear) and a read part that grows with the output load o (every generated token
reads the whole context):

    g_pre(L, U)  = a + b * U/1e3 + c * (U/1e3) * (L/1e3)
    g_read(L, o) = d * o/1e2 + e * (o/1e2) * (L/1e3)          latency ~ g_pre + g_read, seconds

The five coefficients are fitted by non-negative least squares on recorded agent calls (calls.jsonl: latency_s,
prompt_tokens, computed_prompt_tokens = prompt - cached, completion_tokens) of runs on the same reader and GPU.
Latencies include the server's batching with the run's concurrency, so the profile is a calibration of the
deployment setting, not an isolated kernel timing; the fit report (R^2, MAE, per-run means) is stored with it.

    python -m vagent.controller.cost_model fit --runs 'runs/v9_*_A_full_*' 'runs/v9_*_A_method_*' \
        --out configs/controller/cost_qwen3vl8b_l40s.json
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

MAX_LATENCY_S = 900.0


def _rows(run_dir: Path):
    p = run_dir / "calls.jsonl"
    if not p.exists():
        return
    bench = None
    try:
        bench = json.loads((run_dir / "manifest.json").read_text())["dataset"]["name"]
    except Exception:
        pass
    for line in open(p):
        if not line.strip():
            continue
        c = json.loads(line)
        if c.get("usage_id", "agent") != "agent" or c.get("error") or c.get("http_status") != 200 or c.get("retries"):
            continue
        lat, L, o = c.get("latency_s"), c.get("prompt_tokens"), c.get("completion_tokens")
        if not lat or not L or o is None or lat > MAX_LATENCY_S:
            continue
        U = c.get("computed_prompt_tokens")
        if U is None:
            U = L - (c.get("cached_tokens") or 0)
        yield bench, float(lat), float(L), float(max(U, 0)), float(o)


def design(L: np.ndarray, U: np.ndarray, o: np.ndarray) -> np.ndarray:
    u, l, oo = U / 1e3, L / 1e3, o / 1e2
    return np.stack([np.ones_like(u), u, u * l, oo, oo * l], axis=1)


class CostModel:
    KEYS = ("a", "b", "c", "d", "e")

    def __init__(self, params: dict, out_tokens: dict | None = None, meta: dict | None = None):
        self.p = {k: float(params[k]) for k in self.KEYS}
        self.out_tokens = {k: float(v) for k, v in (out_tokens or {}).items()}
        self.meta = meta or {}

    @classmethod
    def load(cls, path: str | Path) -> "CostModel":
        d = json.loads(Path(path).read_text())
        return cls(d["params"], d.get("out_tokens"), {k: v for k, v in d.items() if k not in ("params", "out_tokens")})

    def pre(self, L: float, U: float) -> float:
        """Seconds of prefill for U uncached tokens in a prompt of L tokens."""
        u, l = max(U, 0.0) / 1e3, max(L, 0.0) / 1e3
        return self.p["a"] + self.p["b"] * u + self.p["c"] * u * l

    def read(self, L: float, o: float) -> float:
        """Seconds of decoding o output tokens over a prompt of L tokens (one call)."""
        oo, l = max(o, 0.0) / 1e2, max(L, 0.0) / 1e3
        return self.p["d"] * oo + self.p["e"] * oo * l

    def read_slope(self, o: float) -> float:
        """d g_read / d L (seconds per prompt token) at output load o."""
        return self.p["e"] * (max(o, 0.0) / 1e2) / 1e3

    def out_load(self, bench: str, default: float = 40.0) -> float:
        return self.out_tokens.get(bench, default)


def fit(run_globs: list[str]) -> dict:
    from scipy.optimize import nnls
    runs = sorted({Path(r) for g in run_globs for r in glob.glob(g)})
    data, per_run, bench_out = [], {}, {}
    for r in runs:
        rows = list(_rows(r))
        if not rows:
            continue
        per_run[r.name] = {"n": len(rows), "mean_latency_s": float(np.mean([x[1] for x in rows])),
                           "mean_prompt_tokens": float(np.mean([x[2] for x in rows])),
                           "mean_uncached_tokens": float(np.mean([x[3] for x in rows])),
                           "mean_completion_tokens": float(np.mean([x[4] for x in rows]))}
        for b, lat, L, U, o in rows:
            data.append((lat, L, U, o))
            if b:
                bench_out.setdefault(b, []).append(o)
    if not data:
        raise SystemExit(f"no usable calls in {run_globs}")
    y, L, U, o = (np.array(v, dtype=float) for v in zip(*data))
    X = design(L, U, o)
    coef, _ = nnls(X, y)
    pred = X @ coef
    ss_res, ss_tot = float(np.sum((y - pred) ** 2)), float(np.sum((y - y.mean()) ** 2))
    params = dict(zip(CostModel.KEYS, (float(c) for c in coef)))
    out = {"params": params,
           "units": "g_pre = a + b*U/1e3 + c*(U/1e3)(L/1e3); g_read = d*o/1e2 + e*(o/1e2)(L/1e3); seconds",
           "out_tokens": {b: float(np.mean(v)) for b, v in bench_out.items()},
           "fit": {"n_calls": int(len(y)), "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
                   "mae_s": float(np.mean(np.abs(y - pred))), "median_latency_s": float(np.median(y)),
                   "runs": per_run},
           "run_globs": run_globs}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--runs", nargs="+", required=True, help="run directories or globs (calls.jsonl inside)")
    f.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "fit":
        res = fit(a.runs)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "fit"}, indent=1))
        print(json.dumps({k: v for k, v in res["fit"].items() if k != "runs"}, indent=1))
        for name, st in res["fit"]["runs"].items():
            print(f"  {name[:48]:48s} n={st['n']:5d} lat={st['mean_latency_s']:7.2f}s L={st['mean_prompt_tokens']:8.0f} "
                  f"U={st['mean_uncached_tokens']:8.0f} o={st['mean_completion_tokens']:5.1f}")


if __name__ == "__main__":
    main()
