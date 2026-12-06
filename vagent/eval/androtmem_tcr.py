"""AndroTMem task completion (TCR) under two termination semantics (2026-10-26).

The official scorer replays the gold trajectory to the end whatever the agent does, and a task succeeds
when the final FINISH anchor and its recursive critical dependencies are all correct. FINISH calls on
non-critical steps are not penalised, so an agent that declares FINISH early and keeps repeating it
"gets" the final step for free. In a real environment
the first FINISH ends the episode and nothing after it is executed.

  official     : the official rule, unchanged (kept as the leaderboard-comparable reference).
  first_finish : the agent's first FINISH ends the episode; every gold step after it scores 0 for the
                 task-success test. Step scores (AMS) are not changed. Primary protocol since 2026-10-26
                 (dataset cfg `tcr_protocol`).

Also a re-scorer for finished runs (no model calls; uses the stored step scores):
  python -m vagent.eval.androtmem_tcr --gt data/AndroTMem-Bench/merged_anno_new.jsonl runs/<run> ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

PROTOCOLS = ("first_finish", "official")


def _pred_action_type(pr: Any) -> str | None:
    act = pr.get("action") if isinstance(pr, dict) else pr
    if isinstance(act, dict):
        act = act.get("action")
    return act if isinstance(act, str) and act else None


def first_finish_position(steps: list[dict], pred_by_sid: dict, normalize: Callable[[str], str]) -> int | None:
    """Index (gold step order) of the agent's first FINISH-type action, or None."""
    for j, st in enumerate(steps):
        a = _pred_action_type(pred_by_sid.get(str(st.get("step_index"))))
        if a is not None and normalize(a) == "finish":
            return j
    return None


def task_success(steps: list[dict], step_scores: dict, pred_by_sid: dict, sc, protocol: str = "first_finish") -> dict:
    """Both TCR verdicts for one task. `sc` is the official scorer module; `pred_by_sid` maps
    step_index -> prediction row ({"action": {...}}) or action dict."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"tcr_protocol must be one of {PROTOCOLS}, got {protocol!r}")
    ok_off, _, _, _ = sc.calculate_task_tcr_success(steps, step_scores)
    j = first_finish_position(steps, pred_by_sid, sc.normalize_action_type)
    ss = dict(step_scores)
    if j is not None:
        for st in steps[j + 1:]:
            ss[str(st.get("step_index"))] = 0.0
    ok_ff, _, _, _ = sc.calculate_task_tcr_success(steps, ss)
    out = {"score_official": float(ok_off), "score_first_finish": float(ok_ff),
           "first_finish_step": j, "early_finish": bool(j is not None and j < len(steps) - 1)}
    out["score"] = out["score_first_finish"] if protocol == "first_finish" else out["score_official"]
    return out


def pred_rows_by_sid(ep: dict) -> dict:
    return {str(r.get("step_index")): r.get("prediction") for r in ep.get("prediction") or [] if isinstance(r, dict)}


def rescore_run(run_dir: Path, gt_tasks: dict, protocol: str = "first_finish") -> dict:
    """Recompute the TCR keys of a finished AndroTMem run from its stored step scores. Rewrites the
    episode files, scores.json (metrics.tcr*, protocol) and predictions.jsonl's score column."""
    from vagent.eval.third_party import androtmem
    from vagent.profiling.recorder import Recorder

    sc = androtmem().scorer
    rec = Recorder(run_dir)
    eps = rec.load_episodes()
    n = off = ff = 0
    for ep in eps:
        if not ep.get("step_scores"):
            continue
        t = gt_tasks.get(str(ep.get("sample_id")))
        if t is None:
            continue
        ep.update(task_success(t.get("steps", []), ep["step_scores"], pred_rows_by_sid(ep), sc, protocol))
        rec.write_episode(ep)
        n += 1
        off += ep["score_official"]
        ff += ep["score_first_finish"]
    sp = run_dir / "scores.json"
    scores = json.load(open(sp)) if sp.exists() else {}
    m = scores.setdefault("metrics", {})
    if n:
        m.update({"tcr_official": off / n, "tcr_first_finish": ff / n, "tcr_protocol": protocol,
                  "tcr": (ff if protocol == "first_finish" else off) / n})
    json.dump(scores, open(sp, "w"), indent=1, default=str)
    pp = run_dir / "predictions.jsonl"
    if pp.exists():
        with open(pp, "w") as f:
            for e in eps:
                row = {"sample_id": e["sample_id"], "prediction": e.get("prediction"), "score": e.get("score"),
                       "terminated_by": e.get("terminated_by")}
                for k in ("score_official", "score_first_finish"):
                    if k in e:
                        row[k] = e[k]
                f.write(json.dumps(row, default=str) + "\n")
    return {"run": run_dir.name, "n": n, **{k: m.get(k) for k in ("tcr", "tcr_official", "tcr_first_finish")}}


def main(argv=None):
    from vagent.datasets.base import read_json_any

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--gt", default="data/AndroTMem-Bench/merged_anno_new.jsonl")
    ap.add_argument("--protocol", choices=PROTOCOLS, default="first_finish")
    a = ap.parse_args(argv)
    gt = {str(t["task_id"]): t for t in read_json_any(a.gt)}
    for d in a.run_dirs:
        print(json.dumps(rescore_run(Path(d), gt, a.protocol)))


if __name__ == "__main__":
    main()
