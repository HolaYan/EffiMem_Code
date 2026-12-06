"""run_summary (CIs, cache attribution, KV footprint), image_redundancy and kv bytes/token."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from vagent.profiling.image_redundancy import analyze_run
from vagent.profiling.kv import kv_bytes_per_token
from vagent.profiling.run_summary import ratio_ci, summarize_run

SYS = {"role": "system", "content": "sys"}


def _req(run_dir, call_id, msgs, tools=None):
    (run_dir / "requests").mkdir(parents=True, exist_ok=True)
    json.dump({"request": {"messages": msgs, "tools": tools or []}, "response": {}},
              open(run_dir / "requests" / f"{call_id}.json", "w"))


def _call(cid, ep, t, prompt, cached, step=0, **kw):
    return {"call_id": cid, "episode_id": ep, "usage_id": "agent", "t_start": t, "step": step,
            "prompt_tokens": prompt, "cached_tokens": cached, "computed_prompt_tokens": prompt - cached,
            "completion_tokens": 10, "latency_s": 1.0, **kw}


def _run_dir(tmp_path):
    rd = tmp_path / "run"
    (rd / "episodes").mkdir(parents=True)
    json.dump({"run": {"backend": "openhands", "policy": "noop"},
               "kv_model": {"kv_bytes_per_token": 1000},
               "kv_cache": [{"replica": 0, "kv_capacity_tokens": 100000}]}, open(rd / "manifest.json", "w"))
    json.dump({"dataset": "androtmem", "metrics": {"ams": 0.5}}, open(rd / "scores.json", "w"))
    return rd


def test_ratio_ci_point_and_interval():
    r = ratio_ci([1, 0, 1, 1], [1, 1, 1, 1], n_boot=500)
    assert r["value"] == 0.75 and r["ci95"][0] <= 0.75 <= r["ci95"][1]
    assert ratio_ci([], [])["value"] is None


def test_cache_attribution_append_eviction_rewrite(tmp_path):
    rd = _run_dir(tmp_path)
    m1 = [SYS, {"role": "user", "content": "a"}]
    m2 = m1 + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "b"}]
    m3 = m2 + [{"role": "assistant", "content": "y"}, {"role": "user", "content": "c"}]
    m4 = [SYS, {"role": "user", "content": "SUMMARY"}, {"role": "user", "content": "d"}]  # rewritten
    for cid, m in (("c1", m1), ("c2", m2), ("c3", m3), ("c4", m4)):
        _req(rd, cid, m)
    calls = [
        _call("c1", "e1", 1, 1000, 0),         # first call: 1000 computed
        _call("c2", "e1", 2, 2000, 1000),      # append, cache hit: 1000 new
        _call("c3", "e1", 3, 3000, 0),         # append but nothing cached: 1000 new + 2000 eviction
        _call("c4", "e1", 4, 1500, 200),       # rewrite: prompt shrank, 1300 recomputed
    ]
    pd.DataFrame(calls).to_parquet(rd / "calls.parquet")
    json.dump({"episode_id": "e1", "step_scores": {"1": 1.0, "2": 0.0}}, open(rd / "episodes" / "e1.json", "w"))
    s = summarize_run(rd)
    b = s["cache"]["computed_breakdown"]
    assert b == {"first_call": 1000, "new": 2000, "eviction": 2000, "rewrite": 1300, "unknown": 0}
    assert s["cache"]["n_calls"] == {"first": 1, "append": 2, "rewrite": 1, "unknown": 0}
    assert s["cache"]["append_miss_rate"] == 0.5
    assert s["accuracy"]["ams"]["value"] == 0.5 and s["accuracy"]["ams"]["n_steps"] == 2
    kv = s["kv"]
    assert kv["per_episode_peak_tokens"]["max"] == 3010 and kv["per_episode_peak_gb"]["max"] == pytest.approx(3.01e-3)
    assert kv["pool_capacity_tokens"] == [100000]
    assert (rd / "summary.json").exists()


def test_tools_change_counts_as_rewrite(tmp_path):
    rd = _run_dir(tmp_path)
    m1 = [SYS, {"role": "user", "content": "a"}]
    _req(rd, "c1", m1, tools=[{"name": "t1"}])
    _req(rd, "c2", m1 + [{"role": "user", "content": "b"}], tools=[{"name": "t2"}])
    pd.DataFrame([_call("c1", "e", 1, 100, 0), _call("c2", "e", 2, 200, 0)]).to_parquet(rd / "calls.parquet")
    assert summarize_run(rd, write=False)["cache"]["n_calls"]["rewrite"] == 1


def test_server_metrics_sessions_and_coverage(tmp_path):
    rd = _run_dir(tmp_path)
    _req(rd, "c1", [SYS])
    pd.DataFrame([_call("c1", "e", 0.0, 100, 0), _call("c2", "e", 100.0, 100, 0)]).to_parquet(rd / "calls.parquet")
    pd.DataFrame([  # counter starts at 5 (earlier runs on the same server); restart in session 1
        {"t": 0.0, "replica": 0, "session": 0, "num_preemptions": 5, "kv_cache_usage": 0.2, "num_waiting": 0},
        {"t": 40.0, "replica": 0, "session": 0, "num_preemptions": 8, "kv_cache_usage": 0.9, "num_waiting": 3},
        {"t": 80.0, "replica": 0, "session": 1, "num_preemptions": 0, "kv_cache_usage": 0.5, "num_waiting": 1},
        {"t": 100.0, "replica": 0, "session": 1, "num_preemptions": 2, "kv_cache_usage": 0.4, "num_waiting": 0},
    ]).to_parquet(rd / "server_metrics.parquet")
    srv = summarize_run(rd, write=False)["kv"]["server"]
    assert srv["preemptions"] == 5 and srv["kv_usage_max"] == 0.9 and srv["waiting_max"] == 3
    assert srv["coverage"] == pytest.approx(0.6)  # 40 s + 20 s of a 100 s run


def test_doc_page_views(tmp_path):
    rd = _run_dir(tmp_path)
    json.dump({"dataset": "mmlongbench_doc", "metrics": {"extractor": "none"}}, open(rd / "scores.json", "w"))
    pd.DataFrame([_call("c1", "e", 1, 100, 0)]).to_parquet(rd / "calls.parquet")
    steps = [{"tool": "view_pages", "args": {"pages": [1, 2], "doc_id": "d"}},
             {"tool": "crop_region", "args": {"page": 1}},
             {"tool": "view_pages", "args": {"pages": [2, 3], "doc_id": "d"}}]
    json.dump({"episode_id": "e", "score": 1.0, "steps": steps}, open(rd / "episodes" / "e.json", "w"))
    s = summarize_run(rd, write=False)
    assert s["doc_page_views"]["page_views"] == 4 and s["doc_page_views"]["repeated_page_views"] == 1
    assert s["accuracy"]["acc_raw"]["value"] == 1.0


def test_image_redundancy(tmp_path):
    rd = _run_dir(tmp_path)
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (200, 100), dtype=np.uint8)
    other = rng.integers(0, 255, (200, 100), dtype=np.uint8)
    half = base.copy()
    half[100:] = other[100:]  # bottom half changed
    paths = []
    for i, arr in enumerate([base, base, half, other]):
        p = tmp_path / f"img{i}.png"
        Image.fromarray(arr).save(p)
        paths.append(f"file://{p}")
    img = lambda u: {"type": "image_url", "image_url": {"url": u}}
    _req(rd, "c1", [SYS, {"role": "user", "content": [img(paths[0]), img(paths[1])]}])
    _req(rd, "c2", [SYS, {"role": "user", "content": [img(u) for u in paths]}])
    pd.DataFrame([_call("c1", "e", 1, 100, 0, **{"seg_tokens.hist_image": 50, "seg_tokens.obs_current_image": 50}),
                  _call("c2", "e", 2, 100, 0, **{"seg_tokens.hist_image": 300, "seg_tokens.obs_current_image": 100})]
                 ).to_parquet(rd / "calls.parquet")
    s = analyze_run(rd)["summary"]
    assert s["n_images"] == 4 and s["n_pairs"] == 3 and s["missing_files"] == 0
    assert s["exact_dup_consecutive_rate"] == pytest.approx(1 / 3, abs=1e-4)  # img0 -> img1
    assert s["near_dup_consecutive_rate"] == pytest.approx(1 / 3, abs=1e-4)
    # history tokens: c1 has 1 hist pair (dup, 50 tok/img); c2 has 3 pairs at 100 tok/img, first is dup
    assert s["near_dup_hist_image_token_share"] == pytest.approx((50 + 100) / (50 + 300), abs=1e-4)
    ua = json.load(open(rd / "image_redundancy.json"))["per_episode"][0]["unchanged_area_mean"]
    assert 0.3 < ua < 0.7  # (1.0 + ~0.5 + ~0.0) / 3
    assert summarize_run(rd, write=False)["image_redundancy"]["n_images"] == 4


def test_image_redundancy_missing_files_and_path_map(tmp_path):
    rd = _run_dir(tmp_path)
    Image.fromarray(np.zeros((10, 10), np.uint8)).save(tmp_path / "a.png")
    img = {"type": "image_url", "image_url": {"url": "file:///cluster/x/a.png"}}
    _req(rd, "c1", [SYS, {"role": "user", "content": [img, img]}])
    pd.DataFrame([_call("c1", "e", 1, 100, 0)]).to_parquet(rd / "calls.parquet")
    assert analyze_run(rd, write=False)["summary"]["missing_files"] == 1
    s = analyze_run(rd, path_map=[("/cluster/x", str(tmp_path))], write=False)["summary"]
    assert s["missing_files"] == 0


def test_kv_bytes_per_token():
    qwen3vl8b = {"text_config": {"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
                                 "head_dim": 128, "hidden_size": 4096, "torch_dtype": "bfloat16"}}
    assert kv_bytes_per_token(qwen3vl8b)["kv_bytes_per_token"] == 2 * 36 * 8 * 128 * 2
    assert kv_bytes_per_token(qwen3vl8b, "fp8_e4m3")["kv_bytes_per_token"] == 2 * 36 * 8 * 128
    hybrid = {"num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2, "hidden_size": 512,
              "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
              "dtype": "bfloat16"}
    r = kv_bytes_per_token(hybrid)
    assert r["n_kv_layers"] == 2 and r["head_dim"] == 64 and r["kv_bytes_per_token"] == 2 * 2 * 2 * 64 * 2


def test_overflow_call_without_usage_does_not_crash(tmp_path):
    """A context-overflow call has no usage (NaN in parquet); summarizing must not fail on it."""
    import pandas as pd
    from vagent.profiling.run_summary import _load_calls
    d = tmp_path / "r"
    d.mkdir()
    pd.DataFrame([{"usage_id": "agent", "call_id": "a", "episode_id": "e", "prompt_tokens": 100.0,
                   "computed_prompt_tokens": 40.0},
                  {"usage_id": "agent", "call_id": "b", "episode_id": "e", "prompt_tokens": float("nan"),
                   "computed_prompt_tokens": float("nan"), "context_overflow": True}]).to_parquet(d / "calls.parquet")
    rows = _load_calls(d)
    assert rows[1]["prompt_tokens"] is None and rows[1]["computed_prompt_tokens"] is None
    assert int(rows[1].get("prompt_tokens") or 0) == 0
