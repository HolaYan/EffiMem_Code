"""Per-run efficiency / diagnostic summary -> runs/<id>/summary.json.

Written automatically after scoring; can be (re)computed for existing runs:

    python -m vagent.profiling.run_summary runs/<id> [runs/<id2> ...] [--table out.csv]
                                           [--kv-bytes-per-token 147456]

Sections
  accuracy        task-level bootstrap 95% CIs (resampling episodes, i.e. tasks), per metric.
                  MMLB reports both the official raw score (agent answer, no extractor) and the
                  extractor (proxy) score when available.
  cache           where computed (non-cached) prompt tokens come from, by comparing each agent
                  request with the previous one of the same episode (needs requests/):
                    new          tokens appended since the previous request (unavoidable)
                    eviction     re-computation although the prompt was append-only => the
                                 cached prefix had been evicted (inferred; vLLM does not report
                                 evictions per request)
                    rewrite      re-computation after the prompt prefix changed (policy rewrote
                                 history; may also contain eviction)
  kv              per-request / per-episode KV footprint in tokens and GB, KV token-seconds
                  (occupancy integral), and server-side KV usage / preemptions / waiting, plus how
                  much of the run the server metrics actually cover.
  doc_page_views  document tasks: how often the agent views a page it has already viewed.
  image_redundancy  copied from image_redundancy.json if scripts/image_redundancy.py was run.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from vagent.profiling.recorder import load_request

BOOT = 2000
MISS_SLACK = 256  # recomputed tokens below this are block-rounding noise, not a cache miss


# ---------------------------------------------------------------------------------------------
# loading
def _load_calls(run_dir: Path) -> list[dict]:
    pq = run_dir / "calls.parquet"
    if pq.exists():
        import pandas as pd
        rows = pd.read_parquet(pq).to_dict("records")
    elif (run_dir / "calls.jsonl").exists():
        rows = [json.loads(l) for l in open(run_dir / "calls.jsonl") if l.strip()]
    else:
        rows = []
    # parquet stores missing numbers as NaN, and NaN is truthy (`nan or 0` is nan): failed calls such as
    # context overflows carry no usage, so turn NaN back into None before any int() conversion
    rows = [{k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()} for r in rows]
    return [r for r in rows if r.get("usage_id", "agent") == "agent"]


def _load_episodes(run_dir: Path) -> list[dict]:
    out = []
    for p in sorted((run_dir / "episodes").glob("*.json")):
        try:
            out.append(json.load(open(p)))
        except Exception:
            pass
    return out


def _json(path: Path) -> dict:
    try:
        return json.load(open(path))
    except Exception:
        return {}


# ---------------------------------------------------------------------------------------------
# accuracy with task-level bootstrap CIs
def ratio_ci(num: list[float], den: list[float], n_boot: int = BOOT, seed: int = 0) -> dict:
    """Point estimate sum(num)/sum(den) and a 95% percentile CI from resampling units (tasks)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    if n == 0 or den.sum() == 0:
        return {"value": None, "ci95": None, "n_units": n}
    point = float(num.sum() / den.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    d = den[idx].sum(1)
    boots = np.where(d > 0, num[idx].sum(1) / np.where(d > 0, d, 1), np.nan)
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"value": point, "ci95": [float(lo), float(hi)], "n_units": n}


def accuracy(episodes: list[dict], scores: dict, n_boot: int = BOOT) -> dict:
    ds = scores.get("dataset") or (episodes[0].get("dataset") if episodes else "")
    out: dict = {"dataset": ds, "unit": "task (episode)"}
    if ds == "androtmem":
        # AMS over all gold steps (missing / unpredicted steps count 0), clustered by task
        num = [sum(float(v or 0) for v in (e.get("step_scores") or {}).values()) for e in episodes]
        den = [len(e.get("step_scores") or {}) for e in episodes]
        out["ams"] = ratio_ci(num, den, n_boot)
        out["ams"]["n_steps"] = int(sum(den))
        out["note"] = "TCR has no CI here (needs the official required-step chains)"
    else:
        num = [float(e.get("score") or 0) for e in episodes]
        name = {"slidevqa": "em", "xldocbench": "acc_provisional"}.get(ds, "acc")
        if ds == "mmlongbench_doc":
            name = "acc_proxy" if (scores.get("metrics") or {}).get("extractor", "proxy") != "none" else "acc_raw"
        out[name] = ratio_ci(num, [1] * len(num), n_boot)
        if any("score_raw" in e for e in episodes):
            out["acc_raw"] = ratio_ci([float(e.get("score_raw") or 0) for e in episodes], [1] * len(num), n_boot)
        elif ds == "mmlongbench_doc" and name != "acc_raw":
            out["acc_raw"] = {"value": None, "note": "not recorded: re-score with `python -m vagent.runner score`"}
    out["scores_json_metrics"] = scores.get("metrics")
    return out


# ---------------------------------------------------------------------------------------------
# cache attribution
def _messages(run_dir: Path, call_id: str) -> list[str] | None:
    try:
        rec = load_request(run_dir, call_id)
        if rec is None:
            return None
        req = rec["request"]
    except Exception:
        return None
    msgs = [json.dumps(req.get("tools"), sort_keys=True, ensure_ascii=False)]  # tools are part of the prefix
    return msgs + [json.dumps(m, sort_keys=True, ensure_ascii=False) for m in req.get("messages", [])]


def _relation(prev: list[str] | None, cur: list[str] | None) -> str:
    if prev is None or cur is None:
        return "unknown"
    if len(cur) >= len(prev) and all(a == b for a, b in zip(prev, cur)):
        return "append"
    return "rewrite"


def cache_attribution(run_dir: Path, calls: list[dict]) -> dict:
    by_ep: dict[str, list[dict]] = defaultdict(list)
    for c in calls:
        by_ep[c["episode_id"]].append(c)
    tot = defaultdict(float)
    n = defaultdict(int)
    buckets = defaultdict(lambda: [0, 0])  # prompt-length bucket -> [append calls, misses]
    edges = [5_000, 10_000, 20_000, 30_000]
    for ep_calls in by_ep.values():
        ep_calls.sort(key=lambda c: (c.get("t_start") or 0, c.get("step") or 0))
        prev_msgs, prev_prompt = None, None
        for c in ep_calls:
            prompt = int(c.get("prompt_tokens") or 0)
            computed = int(c.get("computed_prompt_tokens") if c.get("computed_prompt_tokens") is not None
                           else prompt - int(c.get("cached_tokens") or 0))
            msgs = _messages(run_dir, c["call_id"])
            tot["computed"] += computed
            tot["logical"] += prompt
            if prev_prompt is None:
                tot["first_call"] += computed
                n["first"] += 1
            else:
                rel = _relation(prev_msgs, msgs)
                n[rel] += 1
                new = max(0, prompt - prev_prompt)
                excess = max(0, computed - new)
                if excess <= MISS_SLACK:
                    tot["new"] += computed
                    excess = 0
                else:
                    tot["new"] += computed - excess
                if rel == "append":
                    tot["eviction"] += excess
                    b = sum(prev_prompt > e for e in edges)
                    buckets[b][0] += 1
                    buckets[b][1] += int(excess > 0)
                    n["append_miss"] += int(excess > 0)
                elif rel == "rewrite":
                    tot["rewrite"] += excess
                    n["rewrite_miss"] += int(excess > 0)
                else:
                    tot["unknown"] += excess
            prev_msgs, prev_prompt = msgs, prompt
    comp = tot["computed"] or 1
    labels = ["<5K", "5-10K", "10-20K", "20-30K", ">30K"]
    return {
        "logical_prompt_tokens": int(tot["logical"]), "computed_prompt_tokens": int(tot["computed"]),
        "computed_breakdown": {k: int(tot[k]) for k in ("first_call", "new", "eviction", "rewrite", "unknown")},
        "computed_share": {k: round(tot[k] / comp, 4) for k in ("first_call", "new", "eviction", "rewrite", "unknown")},
        "n_calls": {k: n[k] for k in ("first", "append", "rewrite", "unknown")},
        "append_miss_rate": round(n["append_miss"] / n["append"], 4) if n["append"] else None,
        "rewrite_miss_rate": round(n["rewrite_miss"] / n["rewrite"], 4) if n["rewrite"] else None,
        "append_miss_rate_by_prev_prompt": {labels[b]: {"n": v[0], "miss_rate": round(v[1] / v[0], 4)}
                                            for b, v in sorted(buckets.items()) if v[0]},
        "requests_available": n["unknown"] == 0,
        "miss_slack_tokens": MISS_SLACK,
    }


# ---------------------------------------------------------------------------------------------
# KV footprint
def _pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def kv_footprint(run_dir: Path, manifest: dict, calls: list[dict], kv_bytes_per_token: int | None = None) -> dict:
    bpt = kv_bytes_per_token or (manifest.get("kv_model") or {}).get("kv_bytes_per_token")
    gb = (lambda t: round(t * bpt / 1e9, 6) if t is not None else None) if bpt else (lambda t: None)
    per_call = np.array([int(c.get("prompt_tokens") or 0) + int(c.get("completion_tokens") or 0) for c in calls])
    tok_s = float(sum((int(c.get("prompt_tokens") or 0) + int(c.get("completion_tokens") or 0))
                      * float(c.get("latency_s") or 0) for c in calls))
    peaks: dict[str, int] = defaultdict(int)
    for c, t in zip(calls, per_call):
        peaks[c["episode_id"]] = max(peaks[c["episode_id"]], int(t))
    pk = np.array(list(peaks.values()))
    out = {
        "kv_bytes_per_token": bpt,
        "per_request_tokens": {"p50": _pct(per_call, 50), "p90": _pct(per_call, 90), "max": _pct(per_call, 100)},
        "per_episode_peak_tokens": {"p50": _pct(pk, 50), "p90": _pct(pk, 90), "max": _pct(pk, 100)},
        "kv_token_seconds": tok_s,
    }
    out["per_request_gb"] = {k: gb(v) for k, v in out["per_request_tokens"].items()}
    out["per_episode_peak_gb"] = {k: gb(v) for k, v in out["per_episode_peak_tokens"].items()}
    out["kv_gb_seconds"] = gb(tok_s)
    cap = [r.get("kv_capacity_tokens") for r in manifest.get("kv_cache") or [] if r.get("kv_capacity_tokens")]
    out["pool_capacity_tokens"] = cap or None
    sm = run_dir / "server_metrics.parquet"
    if sm.exists():
        import pandas as pd
        s = pd.read_parquet(sm)
        if "session" not in s.columns:
            s["session"] = 0
        srv = {"n_samples": int(len(s))}
        if "kv_cache_usage" in s:
            u = s["kv_cache_usage"].dropna().to_numpy()
            srv.update(kv_usage_p50=_pct(u, 50), kv_usage_p95=_pct(u, 95), kv_usage_max=_pct(u, 100))
        if "num_preemptions" in s:
            # cumulative counter since server start (a server may serve several runs, or restart
            # between sessions): count the increase within each (session, replica)
            g = s.dropna(subset=["num_preemptions"]).groupby(["session", "replica"])["num_preemptions"]
            srv["preemptions"] = int((g.max() - g.min()).sum())
        if "num_waiting" in s:
            srv["waiting_max"] = float(s["num_waiting"].max())
        for col, key in (("prefill_time_s_total", "prefill_time_s"), ("decode_time_s_total", "decode_time_s"),
                         ("inference_time_s_total", "inference_time_s")):
            if col in s:  # cumulative counters: increase within each (session, replica)
                g = s.dropna(subset=[col]).groupby(["session", "replica"])[col]
                srv[key] = float((g.max() - g.min()).sum())
        ts = [float(c["t_start"]) for c in calls if c.get("t_start") is not None]
        if ts and "t" in s and len(s):
            span = max(ts) - min(ts)
            covered = float(s.groupby("session")["t"].agg(lambda x: x.max() - x.min()).sum())
            srv["run_span_s"] = round(span, 1)
            srv["coverage"] = round(min(1.0, covered / span), 3) if span > 0 else None
        out["server"] = srv
    return out


# ---------------------------------------------------------------------------------------------
# document tasks: repeated page views
def page_view_redundancy(episodes: list[dict]) -> dict | None:
    views = crops = rep_views = 0
    per_ep = []
    found = False
    for e in episodes:
        seen: set = set()
        ev = er = 0
        for st in e.get("steps") or []:
            args = st.get("args") or {}
            if st.get("tool") == "view_pages":
                found = True
                doc = args.get("doc_id")
                for p in args.get("pages") or []:
                    ev += 1
                    if (doc, p) in seen:
                        er += 1
                    seen.add((doc, p))
            elif st.get("tool") == "crop_region":
                crops += 1
        views += ev
        rep_views += er
        if ev:
            per_ep.append(er / ev)
    if not found:
        return None
    return {"page_views": views, "repeated_page_views": rep_views,
            "repeated_share": round(rep_views / views, 4) if views else None,
            "episodes_with_repeats": int(sum(1 for r in per_ep if r > 0)), "n_episodes_viewing": len(per_ep),
            "crop_calls": crops}


# ---------------------------------------------------------------------------------------------
def summarize_run(run_dir: str | Path, kv_bytes_per_token: int | None = None, write: bool = True) -> dict:
    run_dir = Path(run_dir)
    manifest, scores = _json(run_dir / "manifest.json"), _json(run_dir / "scores.json")
    calls, episodes = _load_calls(run_dir), _load_episodes(run_dir)
    run = manifest.get("run") or {}
    out = {"run_id": run_dir.name, "dataset": scores.get("dataset"), "backend": run.get("backend"),
           "policy": run.get("policy"), "git_commit": manifest.get("git_commit"),
           "n_episodes": len(episodes), "n_agent_calls": len(calls)}
    out["accuracy"] = accuracy(episodes, scores)
    out["cache"] = cache_attribution(run_dir, calls)
    out["kv"] = kv_footprint(run_dir, manifest, calls, kv_bytes_per_token)
    pv = page_view_redundancy(episodes)
    if pv is not None:
        out["doc_page_views"] = pv
    red = _json(run_dir / "image_redundancy.json")
    if red:
        out["image_redundancy"] = red.get("summary", red)
    if write:
        with open(run_dir / "summary.json", "w") as f:
            json.dump(out, f, indent=1, default=str)
    return out


def table_row(s: dict) -> dict:
    acc = s["accuracy"]
    key = next((k for k in ("ams", "acc_raw", "acc", "acc_proxy", "em", "acc_provisional")
                if isinstance(acc.get(k), dict) and acc[k].get("value") is not None), None)
    a = acc.get(key) or {}
    c, kv = s["cache"], s["kv"]
    srv = kv.get("server") or {}
    return {
        "run": s["run_id"], "metric": key, "value": a.get("value"),
        "ci_lo": (a.get("ci95") or [None, None])[0], "ci_hi": (a.get("ci95") or [None, None])[1],
        "logical_M": c["logical_prompt_tokens"] / 1e6, "computed_M": c["computed_prompt_tokens"] / 1e6,
        "eviction_share": c["computed_share"]["eviction"], "rewrite_share": c["computed_share"]["rewrite"],
        "append_miss_rate": c["append_miss_rate"],
        "ep_peak_kv_p50": kv["per_episode_peak_tokens"]["p50"], "ep_peak_kv_max": kv["per_episode_peak_tokens"]["max"],
        "kv_usage_max": srv.get("kv_usage_max"), "preemptions": srv.get("preemptions"),
        "prefill_time_s": srv.get("prefill_time_s"), "decode_time_s": srv.get("decode_time_s"),
        "metrics_coverage": srv.get("coverage"),
        "repeated_page_share": (s.get("doc_page_views") or {}).get("repeated_share"),
        "near_dup_hist_img_token_share": (s.get("image_redundancy") or {}).get("near_dup_hist_image_token_share"),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--table", default=None, help="also write a one-row-per-run CSV")
    ap.add_argument("--kv-bytes-per-token", type=int, default=None,
                    help="override (old runs have no kv_model in the manifest)")
    args = ap.parse_args(argv)
    rows = []
    for d in args.run_dirs:
        s = summarize_run(d, args.kv_bytes_per_token)
        rows.append(table_row(s))
    import pandas as pd
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.round(3).to_string(index=False))
    if args.table:
        df.to_csv(args.table, index=False)


if __name__ == "__main__":
    main()
