"""v8 (2026-10-26): GPU sampler parsing and per-task resource readouts (paper-draft efficiency protocol)."""
import json

import pandas as pd

from vagent.profiling.gpu_sampler import parse_csv
from vagent.profiling.resources import episode_resources, paired_ratios, summarize


def test_parse_nvidia_smi_csv():
    rows = parse_csv("0, 41000, 46068, 85\n1, 20000, 46068, 10\nbad line\n", t=100.0)
    assert [r["gpu"] for r in rows] == [0, 1] and rows[0]["mem_used_mib"] == 41000.0 and rows[1]["util_pct"] == 10.0


def _run(tmp_path, name, gpu_rows, metrics_rows, episodes, calls):
    d = tmp_path / name
    (d / "episodes").mkdir(parents=True)
    pd.DataFrame(gpu_rows).to_parquet(d / "gpu_samples.parquet", index=False)
    pd.DataFrame(metrics_rows).to_parquet(d / "server_metrics.parquet", index=False)
    (d / "manifest.json").write_text(json.dumps({"kv_cache": [{"kv_capacity_tokens": 1000}],
                                                 "kv_model": {"kv_bytes_per_token": 1e6}}))
    for e in episodes:
        (d / "episodes" / f"{e['episode_id']}.json").write_text(json.dumps(e))
    pd.DataFrame(calls).to_parquet(d / "calls.parquet", index=False)
    return d


def test_episode_resources_window_peaks_and_ratios(tmp_path):
    # two GPUs: the SUM at the same sample is what counts (t=1: 10+30=40 is the peak, not 30+30 across samples)
    gpu = [{"t": 0.0, "gpu": 0, "mem_used_mib": 30.0}, {"t": 0.0, "gpu": 1, "mem_used_mib": 5.0},
           {"t": 1.0, "gpu": 0, "mem_used_mib": 10.0}, {"t": 1.0, "gpu": 1, "mem_used_mib": 30.0},
           {"t": 5.0, "gpu": 0, "mem_used_mib": 99.0}, {"t": 5.0, "gpu": 1, "mem_used_mib": 99.0}]   # outside window
    met = [{"t": 0.5, "replica": 0, "kv_cache_usage": 0.2}, {"t": 1.5, "replica": 0, "kv_cache_usage": 0.5},
           {"t": 6.0, "replica": 0, "kv_cache_usage": 0.9}]
    eps = [{"episode_id": "ds__a", "sample_id": "a", "score": 1.0, "wall_s": 2.0, "n_llm_calls": 2,
            "extra": {"t_start": 0.0, "t_end": 2.0, "controller_s": 0.4, "controller_calls": 2}}]
    calls = [{"episode_id": "ds__a", "prompt_tokens": 100, "cached_tokens": 40},
             {"episode_id": "ds__a", "prompt_tokens": 200, "cached_tokens": 100}]
    d = _run(tmp_path, "cand", gpu, met, eps, calls)
    rows = episode_resources(d)
    r = rows[0]
    assert r["gpu_peak_mib"] == 40.0 and r["kv_peak_tokens"] == 500.0 and abs(r["kv_peak_gb"] - 0.5) < 1e-9
    assert r["uncached_tokens"] == 160.0 and r["controller_ms_per_call"] == 200.0
    s = summarize(rows)
    assert s["n"] == 1 and s["mean_gpu_peak_mib"] == 40.0 and s["total_uncached_tokens"] == 160.0
    # reference run with twice the resources -> ratios 0.5; a missing counter -> None
    eps2 = [{**eps[0], "wall_s": 4.0}]
    gpu2 = [{**g, "mem_used_mib": 2 * g["mem_used_mib"]} for g in gpu]
    calls2 = [{"episode_id": "ds__a", "prompt_tokens": 320, "cached_tokens": 0}]
    ref = _run(tmp_path, "ref", gpu2, met, eps2, calls2)
    pr = paired_ratios(rows, episode_resources(ref))
    assert pr["n_common"] == 1 and pr["gpu_ratio"] == 0.5 and pr["time_ratio"] == 0.5 and pr["uncached_ratio"] == 0.5
    assert pr["kv_ratio"] == 1.0
    eps3 = [{**eps[0], "extra": {}}]   # no window -> gpu/kv n/a
    ref3 = _run(tmp_path, "ref3", gpu, met, eps3, calls)
    pr3 = paired_ratios(rows, episode_resources(ref3))
    assert pr3["gpu_ratio"] is None and pr3["kv_ratio"] is None and pr3["uncached_ratio"] == 1.0


def test_first_finish_cuts_cost_at_the_first_finish(tmp_path):
    """2026-10-27: under protocol first_finish only the calls up to the gold step of the agent's first FINISH count;
    the task window (GPU / KV peaks, wall time) ends with the last of them. Episodes without a FINISH are unchanged."""
    gpu = [{"t": 1.0, "gpu": 0, "mem_used_mib": 10.0}, {"t": 4.0, "gpu": 0, "mem_used_mib": 50.0}]
    met = [{"t": 1.5, "replica": 0, "kv_cache_usage": 0.1}, {"t": 4.5, "replica": 0, "kv_cache_usage": 0.9}]
    eps = [{"episode_id": "ds__a", "sample_id": "a", "score": 1.0, "wall_s": 6.0, "n_llm_calls": 4,
            "first_finish_step": 1, "extra": {"t_start": 0.0, "t_end": 6.0}},
           {"episode_id": "ds__b", "sample_id": "b", "score": 0.0, "wall_s": 6.0, "n_llm_calls": 2,
            "first_finish_step": None, "extra": {"t_start": 0.0, "t_end": 6.0}}]
    calls = [{"episode_id": "ds__a", "step": 0, "t_start": 0.0, "latency_s": 1.0, "prompt_tokens": 100, "cached_tokens": 0},
             {"episode_id": "ds__a", "step": 1, "t_start": 1.0, "latency_s": 1.0, "prompt_tokens": 100, "cached_tokens": 50},
             {"episode_id": "ds__a", "step": 1, "t_start": 2.0, "latency_s": 1.0, "prompt_tokens": 100, "cached_tokens": 50},
             {"episode_id": "ds__a", "step": 2, "t_start": 3.5, "latency_s": 2.0, "prompt_tokens": 100, "cached_tokens": 0},
             {"episode_id": "ds__b", "step": 0, "t_start": 0.0, "latency_s": 1.0, "prompt_tokens": 100, "cached_tokens": 0},
             {"episode_id": "ds__b", "step": 1, "t_start": 3.5, "latency_s": 2.0, "prompt_tokens": 100, "cached_tokens": 0}]
    d = _run(tmp_path, "run", gpu, met, eps, calls)
    full = {r["sample_id"]: r for r in episode_resources(d)}
    ff = {r["sample_id"]: r for r in episode_resources(d, "first_finish")}
    assert full["a"]["uncached_tokens"] == 300.0 and full["a"]["wall_s"] == 6.0 and full["a"]["gpu_peak_mib"] == 50.0
    a = ff["a"]
    assert a["cut_at_step"] == 1 and a["n_llm_calls"] == 3 and a["uncached_tokens"] == 200.0
    assert a["wall_s"] == 3.0 and a["gpu_peak_mib"] == 10.0 and a["kv_peak_tokens"] == 100.0
    assert ff["b"] == full["b"] and "cut_at_step" not in ff["b"]
