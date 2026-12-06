"""Per-task resource readouts for the efficiency table (v8, 2026-10-26; paper-draft efficiency protocol).

For every episode of a run:
  gpu_peak_mib      max over the task window [t_start, t_end] of the sum over GPUs (same sample) of memory.used
                    (gpu_samples.parquet; n/a when the run has no samples in the window)
  kv_peak_tokens    max over the window of kv_cache_usage x kv_capacity_tokens (server_metrics.parquet + manifest);
                    this is the RESIDENT KV pool occupancy of the server, not the physical-block union of this
                    task's live requests (vLLM does not expose that): label it "resident KV", as the protocol asks
  kv_peak_gb        kv_peak_tokens x kv_bytes_per_token (manifest kv_model) / 1e9
  wall_s            whole-task elapsed time (episode record)
  controller_s      time spent inside the context policy (condense) for the task; controller_ms_per_call = / calls
  uncached_tokens   sum over the task's calls of prompt_tokens - cached_tokens (calls.parquet / calls.jsonl)
Windows need `t_start`/`t_end` in episode.extra (written by the runner since v8); older runs get n/a.

Stopping rule (2026-10-27; paper §4.1: "quality and cost are computed separately under each rule"). An AndroTMem
G2 replay runs through the recorded trajectory, so the run's totals are replay-to-end costs. With
protocol="first_finish" an episode's cost is cut at the agent's first FINISH (`first_finish_step` written by
vagent.eval.androtmem_tcr; calls carry the gold step index they decided): only calls with step <= that index
count for uncached tokens and n_llm_calls, the task window ends with the last of them (wall_s and the GPU / KV
peaks follow), and `cut_at_step` records the cut. Episodes without a first FINISH (or non-GUI runs) are unchanged.

    python -m vagent.profiling.resources RUN_DIR [--ref REF_RUN_DIR] [--protocol full|first_finish]
prints per-run means and, with --ref, the paired ratios run/ref on the common task ids (GPU/KV: ratio of mean
task peaks; uncached/time: ratio of totals), as the main table defines them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load_parquet(path: Path):
    if not path.exists():
        return None
    import pandas as pd
    return pd.read_parquet(path)


def _load_calls(run_dir: Path):
    import pandas as pd
    p = run_dir / "calls.parquet"
    if p.exists():
        return pd.read_parquet(p)
    j = run_dir / "calls.jsonl"
    if j.exists():
        rows = [json.loads(line) for line in open(j) if line.strip()]
        return pd.DataFrame(rows) if rows else None
    return None


PROTOCOLS = ("full", "first_finish")


def episode_resources(run_dir: str | Path, protocol: str = "full") -> list[dict]:
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    run_dir = Path(run_dir)
    import pandas as pd
    gpu = _load_parquet(run_dir / "gpu_samples.parquet")
    met = _load_parquet(run_dir / "server_metrics.parquet")
    calls = _load_calls(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text()) if (run_dir / "manifest.json").exists() else {}
    kv_cfg = (manifest.get("kv_cache") or [{}])[0]
    cap = kv_cfg.get("kv_capacity_tokens")
    bpt = (manifest.get("kv_model") or {}).get("kv_bytes_per_token") or kv_cfg.get("kv_bytes_per_token")
    if gpu is not None and len(gpu):
        gsum = gpu.groupby("t", as_index=False)["mem_used_mib"].sum()   # sum over GPUs at the same sample
    else:
        gsum = None
    out = []
    for f in sorted((run_dir / "episodes").glob("*.json")):
        e = json.loads(f.read_text())
        x = e.get("extra") or {}
        t0, t1 = x.get("t_start"), x.get("t_end")
        row = {"episode_id": e["episode_id"], "sample_id": e["sample_id"], "score": e.get("score"),
               "wall_s": e.get("wall_s"), "n_llm_calls": e.get("n_llm_calls"),
               "controller_s": x.get("controller_s"), "controller_calls": x.get("controller_calls"),
               "gpu_peak_mib": None, "kv_peak_tokens": None, "kv_peak_gb": None, "uncached_tokens": None}
        if row["controller_s"] is not None and row["controller_calls"]:
            row["controller_ms_per_call"] = 1000.0 * row["controller_s"] / row["controller_calls"]
        c = None
        if calls is not None and "episode_id" in calls.columns:
            c = calls[calls["episode_id"] == e["episode_id"]]
        j = e.get("first_finish_step")
        if protocol == "first_finish" and j is not None and c is not None and len(c) and "step" in c.columns:
            c = c[c["step"] <= int(j)]
            row["cut_at_step"] = int(j)
            row["n_llm_calls"] = int(len(c))
            if len(c) and "t_start" in c.columns and "latency_s" in c.columns:
                end = float((c["t_start"] + c["latency_s"].fillna(0)).max())
                start = t0 if t0 is not None else float(c["t_start"].min())
                row["wall_s"] = max(0.0, end - start)
                t0, t1 = start, end
        if t0 is not None and t1 is not None:
            if gsum is not None:
                w = gsum[(gsum["t"] >= t0) & (gsum["t"] <= t1)]
                if len(w):
                    row["gpu_peak_mib"] = float(w["mem_used_mib"].max())
            if met is not None and "kv_cache_usage" in met.columns and cap:
                w = met[(met["t"] >= t0) & (met["t"] <= t1)]
                if len(w):
                    row["kv_peak_tokens"] = float(w["kv_cache_usage"].max() * cap)
                    if bpt:
                        row["kv_peak_gb"] = row["kv_peak_tokens"] * bpt / 1e9
        if c is not None and "prompt_tokens" in c.columns:
            cached = c["cached_tokens"].fillna(0) if "cached_tokens" in c.columns else 0
            row["uncached_tokens"] = float((c["prompt_tokens"].fillna(0) - cached).sum())
        out.append(row)
    return out


def summarize(rows: list[dict]) -> dict:
    import pandas as pd
    df = pd.DataFrame(rows)
    s = {"n": len(df)}
    for k in ("gpu_peak_mib", "kv_peak_gb", "wall_s", "controller_ms_per_call", "uncached_tokens"):
        if k in df.columns and df[k].notna().any():
            s[f"mean_{k}"] = float(df[k].mean())
            s[f"coverage_{k}"] = float(df[k].notna().mean())
    if "uncached_tokens" in df.columns:
        s["total_uncached_tokens"] = float(df["uncached_tokens"].fillna(0).sum())
    if "wall_s" in df.columns:
        s["total_wall_s"] = float(df["wall_s"].fillna(0).sum())
        s["p50_wall_s"] = float(df["wall_s"].median())
        s["p95_wall_s"] = float(df["wall_s"].quantile(0.95))
    return s


def paired_ratios(cand: list[dict], ref: list[dict]) -> dict:
    """Main-table ratios on the common sample ids: GPU/KV = ratio of mean task peaks; U/time = ratio of totals.
    A ratio is None when either side lacks the counter on any common task (protocol: missing -> n/a)."""
    import pandas as pd
    a = pd.DataFrame(cand).set_index("sample_id")
    b = pd.DataFrame(ref).set_index("sample_id")
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    out = {"n_common": int(len(common))}

    def ratio(col, how):
        if col not in a.columns or col not in b.columns or a[col].isna().any() or b[col].isna().any() or not len(common):
            return None
        if how == "mean":
            return float(a[col].mean() / b[col].mean()) if b[col].mean() else None
        return float(a[col].sum() / b[col].sum()) if b[col].sum() else None
    out["gpu_ratio"] = ratio("gpu_peak_mib", "mean")
    out["kv_ratio"] = ratio("kv_peak_gb", "mean")
    out["uncached_ratio"] = ratio("uncached_tokens", "sum")
    out["time_ratio"] = ratio("wall_s", "sum")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--ref")
    ap.add_argument("--out", help="write per-episode rows to this CSV")
    ap.add_argument("--protocol", choices=PROTOCOLS, default="full",
                    help="first_finish: GUI costs cut at the agent's first FINISH (same rule as the TCR)")
    a = ap.parse_args(argv)
    rows = episode_resources(a.run_dir, a.protocol)
    print(json.dumps(summarize(rows), indent=1))
    if a.ref:
        print(json.dumps(paired_ratios(rows, episode_resources(a.ref, a.protocol)), indent=1))
    if a.out:
        import pandas as pd
        pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
