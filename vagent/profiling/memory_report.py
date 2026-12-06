"""Offline reader for memory/<episode>.jsonl.

    python -m vagent.profiling.memory_report runs/<run_id> [--episode ID] [--csv]

Prints, per episode, the memory consumption per call (items, tokens in prompt, tokens added / evicted, split by
category) and the residency of every segment (first/last call it was in the prompt, tokens, token-calls = tokens x
number of calls it stayed in the prompt). Also checks coverage: one record per agent call in calls.jsonl.
`--csv` writes memory_report/per_step.csv and memory_report/residency.csv next to the run.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from vagent.memory.log import expand_records


def load_memory(run_dir: str | Path, episode: str | None = None) -> dict[str, list[dict]]:
    d = Path(run_dir) / "memory"
    out: dict[str, list[dict]] = {}
    for p in sorted(d.glob("*.jsonl")) if d.exists() else []:
        if episode and episode not in p.stem:
            continue
        out[p.stem] = expand_records([json.loads(l) for l in open(p) if l.strip()])
    return out


def per_step(recs: list[dict]) -> list[dict]:
    rows = []
    for i, r in enumerate(recs):
        st, pr = r["state"], r["prompt"]
        add = sum(o["tokens"] or 0 for o in r["ops"] if o["op"] == "add")
        ev = sum(o["tokens"] or 0 for o in r["ops"] if o["op"] == "evict")
        row = {"episode_id": r["episode_id"], "call": i, "step": r["step"], "n_items": st["n_items"],
               "n_in_prompt": st["n_in_prompt"], "tokens_in_prompt": st["tokens_in_prompt"],
               "tokens_added": add, "tokens_evicted": ev, "n_ops": len(r["ops"]),
               "ops": ",".join(sorted({o["op"] for o in r["ops"]})),
               "prompt_tokens": pr["prompt_tokens"], "cached_tokens": pr["cached_tokens"],
               "mismatch": bool(r["check"]["expected_missing"] or r["check"]["expected_extra"])}
        for cat, n in pr["by_category"].items():
            row[f"cat.{cat}"] = n
        rows.append(row)
    return rows


def residency(recs: list[dict]) -> list[dict]:
    seg: dict[str, dict] = {}
    for i, r in enumerate(recs):
        for it in r["state"]["items"] or []:
            if not it["in_prompt"]:
                continue
            d = seg.setdefault(it["id"], {"id": it["id"], "kind": it["kind"], "origin_step": it["step"],
                                          "category": it["category"], "tokens": it["tokens"], "first_call": i,
                                          "last_call": i, "calls_present": 0, "meta": it.get("meta") or {}})
            d["last_call"], d["calls_present"] = i, d["calls_present"] + 1
            d["tokens"] = it["tokens"] or d["tokens"]
    n = len(recs)
    for d in seg.values():
        d["token_calls"] = (d["tokens"] or 0) * d["calls_present"]
        d["still_in_last_prompt"] = d["last_call"] == n - 1
    return sorted(seg.values(), key=lambda d: -d["token_calls"])


def coverage(run_dir: str | Path, mem: dict[str, list[dict]]) -> dict:
    calls = [json.loads(l) for l in open(Path(run_dir) / "calls.jsonl")]
    agent = {c["call_id"] for c in calls if c.get("usage_id") == "agent" and c.get("http_status") == 200}
    logged = {r["call_id"] for recs in mem.values() for r in recs}
    return {"agent_calls": len(agent), "logged": len(logged), "missing": len(agent - logged)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--episode", default=None)
    ap.add_argument("--csv", action="store_true")
    a = ap.parse_args(argv)
    mem = load_memory(a.run_dir, a.episode)
    if not mem:
        raise SystemExit("no memory/ logs in this run (was profiling.memory_log disabled?)")
    if a.episode is None:
        print("coverage:", coverage(a.run_dir, mem))
    all_steps, all_res = [], []
    for eid, recs in mem.items():
        rows, res = per_step(recs), residency(recs)
        all_steps += rows
        all_res += [{"episode_id": eid, **{k: v for k, v in d.items() if k != "meta"}, "meta": json.dumps(d["meta"])}
                    for d in res]
        tot_tc = sum(d["token_calls"] for d in res) or 1
        by_kind: dict[str, int] = defaultdict(int)
        for d in res:
            by_kind[d["kind"]] += d["token_calls"]
        ev = sum(r["tokens_evicted"] for r in rows)
        print(f"\n== {eid}: {len(recs)} calls, peak {max(r['tokens_in_prompt'] for r in rows)} tok in prompt, "
              f"{sum(1 for d in res if not d['still_in_last_prompt'])} segments left the prompt ({ev} tok evicted)")
        print("   token-calls by kind:", {k: f"{v / tot_tc:.0%}" for k, v in sorted(by_kind.items())})
        print("   call step items tok_in_prompt +added -evicted ops")
        for r in rows[:: max(1, len(rows) // 12)]:
            print(f"   {r['call']:4d} {r['step']!s:>4} {r['n_items']:5d} {r['tokens_in_prompt']:8d} {r['tokens_added']:7d} "
                  f"{r['tokens_evicted']:7d} {r['ops']}")
    if a.csv:
        out = Path(a.run_dir) / "memory_report"
        out.mkdir(exist_ok=True)
        for name, rows in (("per_step", all_steps), ("residency", all_res)):
            keys = sorted({k for r in rows for k in r})
            with open(out / f"{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, keys)
                w.writeheader()
                w.writerows(rows)
        print("\nwrote", out)


if __name__ == "__main__":
    main()
