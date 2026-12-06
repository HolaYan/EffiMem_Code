"""Was the needed screenshot in the prompt? "Selected away" vs "present but not used" (AndroTMem).

    python -m vagent.profiling.dependency --ref runs/<noop> --cand runs/<k3> runs/<oracle_link> ... [--out DIR]

For every gold step with dependency annotations (extra_info.links: the earlier gold steps it relies on),
look at the agent call that produced the step's action (the last call whose current screenshot is that
gold step) in the run's memory log, and check whether the screenshots of the linked steps were in that
prompt: as the original ("full"), downscaled ("small"), as a recalled copy ("recalled"), or not at all.

    state      all linked screenshots full/recalled -> present; all there but some small -> compressed;
               some missing -> partial; none -> absent; the step was never reached -> no_call

Per run: step-score mean by state (linked steps) next to the mean on steps without links (baseline for
"how hard is a step anyway"). Against a reference (NoOp: everything is always present), per candidate
state: reference vs candidate score on the same steps and how many steps were lost (ref > cand) or won.
Steps lost while their dependencies were absent/partial are what the policy *selected away*; a low
score while present (in NoOp too) is "present but not used" (or not a memory problem at all).

Most meaningful on teacher-forced probe runs (probe.mode=teacher): every run then has identical
histories, so the only difference per step is what the policy kept. On free-running runs the histories
differ after the first divergent step.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from vagent.memory.history_images import gold_pos_of
from vagent.profiling.compare import _androtmem_gold_links, _resolve, dep_distance_group, load_run
from vagent.profiling.recorder import Recorder

STATES = ("present", "compressed", "partial", "absent", "no_call")


def _gold_of(meta: dict, iid: str, id2gold: dict, index_of: dict[str, int] | None = None) -> int | None:
    """Gold step POSITION of an image (step_index values are UUIDs in the real GT)."""
    g = gold_pos_of(meta, index_of)
    if g is not None:
        return g
    for k in ("downscaled_from", "recalled_from"):
        if meta.get(k):
            return id2gold.get(meta[k])
    return id2gold.get(iid)


def prompt_images_by_gold_step(records: list[dict], index_of: dict[str, int] | None = None) -> dict[int, dict[int, str]]:
    """gold step position t -> {gold step position s: how its screenshot was in the prompt of the call
    that acted on t}. `index_of` (step_index -> position) is only needed for logs written before
    ReplayEnv recorded `gold_pos`."""
    id2gold: dict[str, int] = {}
    by_step: dict[int, dict[int, str]] = {}
    for rec in records:
        items = (rec.get("state") or {}).get("items") or []
        for it in items:
            if it.get("is_image"):
                g = _gold_of(it.get("meta") or {}, it["id"], id2gold, index_of)
                if g is not None:
                    id2gold[it["id"]] = g
        cur_gold, cur_step = None, -1
        present: dict[int, str] = {}
        for it in items:
            if not (it.get("is_image") and it.get("in_prompt")):
                continue
            meta = it.get("meta") or {}
            g = id2gold.get(it["id"])
            if g is None:
                continue
            how = "small" if meta.get("downscaled_from") else ("recalled" if meta.get("recalled_from") else "full")
            if how == "full" and (it.get("step") or 0) >= cur_step:
                cur_gold, cur_step = g, it.get("step") or 0
            rank = {"full": 3, "recalled": 2, "small": 1}
            if rank[how] > rank.get(present.get(g, ""), 0):
                present[g] = how
        if cur_gold is not None:
            by_step[cur_gold] = present  # later calls on the same gold step overwrite: the acting call wins
    return by_step


def step_state(t: int, links: list, present: dict[int, str] | None) -> tuple[str, list[str]]:
    if present is None:
        return "no_call", []
    hows = [present.get(src, "absent") for src, *_ in links]
    if all(h == "absent" for h in hows):
        return "absent", hows
    if any(h == "absent" for h in hows):
        return "partial", hows
    if any(h == "small" for h in hows):
        return "compressed", hows
    return "present", hows


def analyze_run(run_dir: str | Path) -> dict:
    run = load_run(run_dir)
    if run.dataset != "androtmem":
        raise ValueError(f"{run.name}: dependency analysis needs AndroTMem (gold links), got {run.dataset}")
    run_dir = Path(run_dir)
    man = json.load(open(run_dir / "manifest.json")) if (run_dir / "manifest.json").exists() else {}
    eps = [json.load(open(p)) for p in sorted((run_dir / "episodes").glob("*.json"))]
    tids = {str(e.get("extra", {}).get("task_id") or e["sample_id"]) for e in eps}
    glinks = _androtmem_gold_links(run_dir, _resolve((man.get("dataset") or {}).get("gt_file")), tids)
    mem = Recorder(run_dir).load_memory()
    units: dict[str, dict] = {}
    for e in eps:
        tid = str(e.get("extra", {}).get("task_id") or e["sample_id"])
        stem = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(e["episode_id"]))
        ss = e.get("step_scores") or {}
        index_of = {sid: i for i, sid in enumerate(ss)}  # insertion order = gold step order
        by_step = prompt_images_by_gold_step(mem.get(stem, []), index_of)
        for sid, score in ss.items():
            links = (glinks.get(tid) or {}).get(sid)
            if links is None:
                continue
            t = index_of[sid]
            u = f"{tid}#{sid}"
            if not links:
                units[u] = {"state": "unlinked", "score": float(score or 0), "dist": "none"}
                continue
            st, hows = step_state(t, links, by_step.get(t))
            units[u] = {"state": st, "hows": hows, "score": float(score or 0), "dist": dep_distance_group(t, links),
                        "relations": sorted({l[1] for l in links})}
    notes = []
    if not glinks:
        notes.append("gold links unavailable (GT file not found)")
    if not mem:
        notes.append("no memory log in the run (profiling.memory_log off?)")
    return {"run": run.name, "policy": run.policy, "units": units, "cluster": run.cluster, "notes": notes}


def summarize(res: dict, ref: dict | None = None) -> dict:
    units = res["units"]
    rows = []
    by = defaultdict(list)
    for u, d in units.items():
        by[d["state"]].append(u)
    for st in ("unlinked",) + STATES:
        us = by.get(st, [])
        if not us:
            continue
        row = {"run": res["run"], "policy": res["policy"], "state": st, "n": len(us),
               "score": sum(units[u]["score"] for u in us) / len(us)}
        if ref is not None:
            common = [u for u in us if u in ref["units"]]
            if common:
                rs = [ref["units"][u]["score"] for u in common]
                cs = [units[u]["score"] for u in common]
                row.update({"n_paired": len(common), "ref_score": sum(rs) / len(rs),
                            "lost": sum(1 for a, b in zip(rs, cs) if b < a),
                            "won": sum(1 for a, b in zip(rs, cs) if b > a)})
        rows.append(row)
    # how often each distance bucket lost its dependencies in this run
    dist_rows = []
    by_d = defaultdict(Counter)
    for d in units.values():
        if d["state"] != "unlinked":
            by_d[d["dist"]][d["state"]] += 1
    for dist in ("1-3", "4-10", ">10"):
        c = by_d.get(dist)
        if c:
            n = sum(c.values())
            dist_rows.append({"run": res["run"], "dist": dist, "n": n,
                              **{f"share_{s}": c.get(s, 0) / n for s in STATES}})
    return {"rows": rows, "dist_rows": dist_rows}


def to_markdown(results: list[dict], summaries: list[dict], ref_name: str | None) -> str:
    L = ["# Dependency presence: selected away vs present but not used (AndroTMem)", "",
         "State of the screenshots a gold step depends on (gold `extra_info.links`) in the prompt of the call "
         "that acted on that step. `unlinked` = steps without dependencies (baseline difficulty)."]
    if ref_name:
        L += ["", f"Reference: `{ref_name}`. `lost` / `won` = steps where the candidate scored lower / higher than "
                  "the reference. Lost steps in `absent` / `partial` = selected away by the policy."]
    L += ["", "| run | policy | state | n | step score | ref score (paired) | lost | won |", "|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        for r in s["rows"]:
            L.append(f"| `{r['run']}` | {r['policy']} | {r['state']} | {r['n']} | {r['score']:.3f} | "
                     + (f"{r['ref_score']:.3f} ({r['n_paired']}) | {r['lost']} | {r['won']} |" if "ref_score" in r
                        else "- | - | - |"))
    L += ["", "## How often dependencies were missing, by dependency distance", "",
          "Distance = step − farthest linked step.", "",
          "| run | distance | linked steps | present | compressed | partial | absent | no call |", "|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        for r in s["dist_rows"]:
            L.append(f"| `{r['run']}` | {r['dist']} | {r['n']} | " + " | ".join(
                f"{100 * r['share_' + st]:.0f}%" for st in STATES) + " |")
    notes = [f"`{r['run']}`: {n}" for r in results for n in r["notes"]]
    if notes:
        L += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=None, help="reference run (NoOp)")
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    ref = analyze_run(a.ref) if a.ref else None
    results = ([ref] if ref else []) + [analyze_run(c) for c in a.cand]
    summaries = [summarize(r, ref if (ref is not None and r is not ref) else None) for r in results]
    md = to_markdown(results, summaries, ref["run"] if ref else None)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "dependency.md").write_text(md)
        rows = [r for s in summaries for r in s["rows"]]
        keys = sorted({k for r in rows for k in r})
        with open(out / "dependency.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(out / "dependency.md")
    else:
        print(md)


if __name__ == "__main__":
    main()
