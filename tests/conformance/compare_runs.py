"""Backend conformance (docs/agent-runtime-architecture.md §4): compare a new backend's run against the reference run.

    python -m tests.conformance.compare_runs runs/<ref_run> runs/<new_run> [--score-tol 2] [--token-tol 0.01]

Checks, per episode: termination reason; per agent call (in order) the env-content token
categories (task / observations / history images and texts; harness-specific system prompt and
tool formatting legitimately differ and are reported, not compared); and the dataset score
within ±score_tol questions. vLLM is not bit-deterministic at temperature 0, hence tolerances.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ENV_CATS = ["task_instruction", "obs_current_image", "obs_current_text", "hist_image", "hist_text_obs",
            "hist_tool_result", "memory_injected"]


def _load(run: Path):
    calls = pd.read_parquet(run / "calls.parquet") if (run / "calls.parquet").exists() else \
        pd.read_json(run / "calls.jsonl", lines=True)
    calls = calls[calls.usage_id == "agent"].sort_values(["episode_id", "t_start"])
    eps = {json.load(open(p))["episode_id"]: json.load(open(p)) for p in (run / "episodes").glob("*.json")}
    scores = json.load(open(run / "scores.json")) if (run / "scores.json").exists() else {}
    return calls, eps, scores


def compare(ref: Path, new: Path, score_tol: float = 2, token_tol: float = 0.01) -> dict:
    rc, re_, rs = _load(ref)
    nc, ne, ns = _load(new)
    problems: list[str] = []
    common = sorted(set(re_) & set(ne))
    if set(re_) != set(ne):
        problems.append(f"episode sets differ: only_ref={sorted(set(re_) - set(ne))[:5]} only_new={sorted(set(ne) - set(re_))[:5]}")
    n_step_diffs = 0
    for eid in common:
        if re_[eid].get("terminated_by") != ne[eid].get("terminated_by"):
            problems.append(f"{eid}: terminated_by {re_[eid].get('terminated_by')} vs {ne[eid].get('terminated_by')}")
        a = rc[rc.episode_id == eid].reset_index(drop=True)
        b = nc[nc.episode_id == eid].reset_index(drop=True)
        if len(a) != len(b):
            problems.append(f"{eid}: {len(a)} vs {len(b)} agent calls")
        for i in range(min(len(a), len(b))):
            for cat in ENV_CATS:
                col = f"seg_tokens.{cat}"
                x, y = float(a.get(col, pd.Series([0] * len(a)))[i] or 0), float(b.get(col, pd.Series([0] * len(b)))[i] or 0)
                if abs(x - y) > token_tol * max(x, y, 1):
                    n_step_diffs += 1
                    problems.append(f"{eid} call {i}: {cat} {x:.0f} vs {y:.0f}")
    score_ref = [e.get("score") or 0 for e in re_.values()]
    score_new = [e.get("score") or 0 for e in ne.values()]
    if abs(sum(score_ref) - sum(score_new)) > score_tol:
        problems.append(f"score differs by more than {score_tol}: {sum(score_ref)} vs {sum(score_new)}")
    harness = {
        "ref": {c: float(rc[f"seg_tokens.{c}"].sum()) for c in ("system_prompt", "tool_schema", "harness_injected", "template_overhead") if f"seg_tokens.{c}" in rc},
        "new": {c: float(nc[f"seg_tokens.{c}"].sum()) for c in ("system_prompt", "tool_schema", "harness_injected", "template_overhead") if f"seg_tokens.{c}" in nc},
    }
    return {"pass": not problems, "n_episodes": len(common), "problems": problems[:50],
            "n_problems": len(problems), "harness_tokens": harness}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--score-tol", type=float, default=2)
    ap.add_argument("--token-tol", type=float, default=0.01)
    a = ap.parse_args(argv)
    res = compare(Path(a.ref), Path(a.new), a.score_tol, a.token_tol)
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
