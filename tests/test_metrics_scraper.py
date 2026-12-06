"""MetricsScraper: KV-cache config parsing and append-on-resume saving."""
from __future__ import annotations

import pandas as pd

from vagent.profiling.metrics_scraper import MetricsScraper, parse_cache_config, parse_prometheus

TEXT = (
    "# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig\n"
    'vllm:cache_config_info{block_size="16",cache_dtype="auto",enable_prefix_caching="True",'
    'gpu_memory_utilization="0.9",num_cpu_blocks="None",num_gpu_blocks="11853"} 1.0\n'
    'vllm:kv_cache_usage_perc{engine="0",model_name="m"} 0.5\n'
)


def test_parse_cache_config():
    info = parse_cache_config(TEXT)
    assert info["block_size"] == 16 and info["num_gpu_blocks"] == 11853
    assert info["kv_capacity_tokens"] == 16 * 11853
    assert info["gpu_memory_utilization"] == "0.9"
    # the info gauge must not leak into the time-series values
    assert parse_prometheus(TEXT) == {"kv_cache_usage": 0.5}


def test_parse_cache_config_missing_or_unsized():
    assert parse_cache_config('vllm:kv_cache_usage_perc{model_name="m"} 0.5\n') is None
    info = parse_cache_config('vllm:cache_config_info{block_size="16",num_gpu_blocks="None"} 1.0\n')
    assert info["num_gpu_blocks"] is None and info["kv_capacity_tokens"] is None


def test_save_appends_on_resume(tmp_path):
    path = tmp_path / "server_metrics.parquet"
    s1 = MetricsScraper([])
    s1.rows = [{"t": 1.0, "replica": 0, "kv_cache_usage": 0.1}, {"t": 2.0, "replica": 0, "kv_cache_usage": 0.2}]
    s1.save(path)
    s2 = MetricsScraper([])
    s2.rows = [{"t": 900.0, "replica": 0, "kv_cache_usage": 0.3}]
    s2.save(path)
    df = pd.read_parquet(path)
    assert df["t"].tolist() == [1.0, 2.0, 900.0]
    assert df["session"].tolist() == [0, 0, 1]


def test_save_appends_to_legacy_file_without_session(tmp_path):
    path = tmp_path / "server_metrics.parquet"
    pd.DataFrame([{"t": 1.0, "replica": 0}]).to_parquet(path, index=False)
    s = MetricsScraper([])
    s.rows = [{"t": 5.0, "replica": 0}]
    s.save(path)
    assert pd.read_parquet(path)["session"].tolist() == [0, 1]


def test_save_without_rows_keeps_existing_file(tmp_path):
    path = tmp_path / "server_metrics.parquet"
    pd.DataFrame([{"t": 1.0, "replica": 0, "session": 0}]).to_parquet(path, index=False)
    MetricsScraper([]).save(path)
    assert len(pd.read_parquet(path)) == 1
