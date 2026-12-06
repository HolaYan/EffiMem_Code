#!/usr/bin/env python
"""Replay a recorded run's exact agent requests against a vLLM server at a chosen concurrency
(E3 redesign): the workload is FIXED - same prompts, same per-episode
order, every output forced to its recorded length - so prefix-cache hits and recomputation reflect
only content (how a policy rewrites its prompt) and deployment (concurrency / KV pressure), never
agent behaviour.

    python scripts/replay_trace.py --run runs/<id> --url http://127.0.0.1:8001 --concurrency 4 \
        [--limit-episodes 50] --out runs/<id>/trace_replay_c4.json

Episodes run concurrently (up to --concurrency at a time); calls within an episode run in recorded
order. Per call: prompt / cached / computed tokens and latency. Summary: totals, computed share,
"ideal" computed (what an append-only prompt with a cache that never evicts would recompute:
the new suffix only) and the excess over it = recomputation caused by eviction or rewriting.
Call the server's /reset_prefix_cache before each replay so runs do not share cache.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import pandas as pd

from vagent.profiling.recorder import load_request


def load_trace(run_dir: Path, limit_episodes: int | None) -> dict[str, list[dict]]:
    calls = pd.read_parquet(run_dir / "calls.parquet")
    calls = calls[(calls.usage_id == "agent") & calls.prompt_tokens.notna()].sort_values("t_start")
    eps: dict[str, list[dict]] = {}
    for ep, g in calls.groupby("episode_id", sort=False):
        eps[ep] = [{"call_id": c, "prompt_tokens": int(p), "completion_tokens": int(k or 0)}
                   for c, p, k in zip(g.call_id, g.prompt_tokens, g.completion_tokens.fillna(0))]
    if limit_episodes:  # the SAME episodes for every run: the first N by id, not by start time
        keep = sorted(eps)[:limit_episodes]
        eps = {k: eps[k] for k in keep}
    return eps


def ideal_computed(seq: list[dict]) -> int:
    """New tokens per call if the previous call's prompt + output were always still cached and the
    prompt only ever appended (rewrites make the real number larger: that difference is the point)."""
    tot, prev = 0, None
    for c in seq:
        if prev is None:
            tot += c["prompt_tokens"]
        else:
            tot += max(0, c["prompt_tokens"] - prev["prompt_tokens"] - prev["completion_tokens"])
        prev = c
    return tot


async def replay_episode(client, url, run_dir, seq, model, sem, out):
    async with sem:
        for c in seq:
            req = load_request(run_dir, c["call_id"], c.get("episode_id"))["request"]
            n = max(1, c["completion_tokens"])
            body = {**req, "model": model or req.get("model"), "stream": False,
                    "max_tokens": n, "min_tokens": n, "ignore_eos": True}  # fixed output length
            t0 = time.time()
            try:
                r = await client.post(url, json=body)
                usage = r.json().get("usage") or {}
                err = None if r.status_code == 200 else r.text[:200]
            except Exception as e:  # keep going: a failed call is recorded, not fatal
                usage, err = {}, repr(e)[:200]
            pt = usage.get("prompt_tokens")
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            out.append({**c, "latency_s": time.time() - t0, "replay_prompt_tokens": pt, "cached_tokens": cached,
                        "computed_tokens": (pt - (cached or 0)) if pt is not None else None, "error": err})


async def main_async(a):
    run_dir = Path(a.run)
    trace = load_trace(run_dir, a.limit_episodes)
    out: list[dict] = []
    sem = asyncio.Semaphore(a.concurrency)
    t0 = time.time()
    async with httpx.AsyncClient(timeout=1800) as client:
        await asyncio.gather(*(replay_episode(client, a.url.rstrip("/") + "/v1/chat/completions", run_dir, seq,
                                              a.model, sem, out) for seq in trace.values()))
    wall = time.time() - t0
    ok = [r for r in out if r["computed_tokens"] is not None]
    computed = sum(r["computed_tokens"] for r in ok)
    prompt = sum(r["replay_prompt_tokens"] for r in ok)
    ideal = sum(ideal_computed(seq) for seq in trace.values())
    summary = {"run": run_dir.name, "concurrency": a.concurrency, "episodes": len(trace), "calls": len(out),
               "failed_calls": len(out) - len(ok), "wall_s": wall,
               "prompt_tokens": prompt, "computed_tokens": computed, "computed_share": computed / max(prompt, 1),
               "ideal_computed_tokens": ideal, "excess_over_ideal": computed - ideal,
               "excess_share_of_computed": (computed - ideal) / max(computed, 1),
               "latency_p50_s": float(pd.Series([r["latency_s"] for r in ok]).median()) if ok else None,
               "tasks_per_hour": len(trace) / wall * 3600 if wall else None}
    res = {"summary": summary, "calls": out}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--url", required=True, help="vLLM base url, e.g. http://127.0.0.1:8001")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit-episodes", type=int, default=None)
    ap.add_argument("--model", default=None, help="served model name (default: the recorded one)")
    ap.add_argument("--out", default=None)
    asyncio.run(main_async(ap.parse_args(argv)))


if __name__ == "__main__":
    main()
