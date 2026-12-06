"""Scrape vLLM /metrics from every replica (docs/agent-runtime-architecture.md §6.4)."""
from __future__ import annotations

import re
import threading
import time

import httpx

# vLLM renamed some gauges across versions; keep both spellings.
WANTED = {
    "vllm:kv_cache_usage_perc": "kv_cache_usage",
    "vllm:gpu_cache_usage_perc": "kv_cache_usage",
    "vllm:prefix_cache_queries_total": "prefix_cache_queries",
    "vllm:prefix_cache_hits_total": "prefix_cache_hits",
    "vllm:gpu_prefix_cache_queries_total": "prefix_cache_queries",
    "vllm:gpu_prefix_cache_hits_total": "prefix_cache_hits",
    "vllm:num_requests_running": "num_running",
    "vllm:num_requests_waiting": "num_waiting",
    "vllm:num_preemptions_total": "num_preemptions",
    "vllm:prompt_tokens_total": "prompt_tokens_total",
    "vllm:generation_tokens_total": "generation_tokens_total",
    # GPU-time proxies (2026-10-13): cumulative per-request engine time.
    # Summed over requests, so under batching they exceed wall time; differences between runs on the same
    # hardware are what matters. Prefill and decode are separate because prefix caching only saves prefill.
    "vllm:request_prefill_time_seconds_sum": "prefill_time_s_total",
    "vllm:request_decode_time_seconds_sum": "decode_time_s_total",
    "vllm:request_inference_time_seconds_sum": "inference_time_s_total",
}
_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)")
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')

# Info gauge carrying the KV-cache configuration as labels (vLLM v1). The pool size in tokens
# is num_gpu_blocks * block_size; it is shared by all requests on that replica.
CACHE_INFO_METRICS = ("vllm:cache_config_info",)
CACHE_INFO_KEEP = ("block_size", "num_gpu_blocks", "num_cpu_blocks", "gpu_memory_utilization",
                   "cache_dtype", "enable_prefix_caching", "num_gpu_blocks_override", "swap_space")


def parse_prometheus(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        name, val = m.group(1), m.group(3)
        key = WANTED.get(name)
        if key is None:
            continue
        try:
            out[key] = out.get(key, 0.0) + float(val)  # sum over label sets (e.g. per-engine)
        except ValueError:
            pass
    return out


def parse_labels(label_block: str | None) -> dict[str, str]:
    if not label_block:
        return {}
    return {k: v.replace('\\"', '"') for k, v in _LABEL.findall(label_block)}


def _as_int(v) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def parse_cache_config(text: str) -> dict | None:
    """KV-cache configuration from the `vllm:cache_config_info` info gauge, or None if absent.

    Returns the relevant labels plus `kv_capacity_tokens = num_gpu_blocks * block_size` (None
    when either label is missing / "None", e.g. on a server version that registers the gauge
    before the KV pool is sized)."""
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m or m.group(1) not in CACHE_INFO_METRICS:
            continue
        labels = parse_labels(m.group(2))
        info: dict = {k: labels[k] for k in CACHE_INFO_KEEP if k in labels}
        blocks, bsz = _as_int(labels.get("num_gpu_blocks")), _as_int(labels.get("block_size"))
        info["num_gpu_blocks"], info["block_size"] = blocks, bsz
        info["kv_capacity_tokens"] = blocks * bsz if blocks is not None and bsz is not None else None
        return info
    return None


class MetricsScraper:
    def __init__(self, replicas: list[str], interval_s: float = 5.0):
        self.replicas = [r.rstrip("/") for r in replicas]
        self.interval_s = interval_s
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def scrape_once(self) -> list[dict]:
        rows = []
        t = time.time()
        for i, base in enumerate(self.replicas):
            try:
                r = httpx.get(base + "/metrics", timeout=5)
                vals = parse_prometheus(r.text)
                rows.append({"t": t, "replica": i, **vals})
            except Exception as e:
                rows.append({"t": t, "replica": i, "scrape_error": repr(e)[:200]})
        self.rows.extend(rows)
        return rows

    def kv_cache_info(self) -> list[dict]:
        """One-off read of each replica's KV-cache configuration (for the manifest)."""
        out = []
        for i, base in enumerate(self.replicas):
            try:
                info = parse_cache_config(httpx.get(base + "/metrics", timeout=5).text)
                out.append({"replica": i, **(info or {"error": "vllm:cache_config_info not exported"})})
            except Exception as e:
                out.append({"replica": i, "error": repr(e)[:200]})
        return out

    def start(self) -> "MetricsScraper":
        def loop():
            while not self._stop.is_set():
                self.scrape_once()
                self._stop.wait(self.interval_s)
        self._thread = threading.Thread(target=loop, daemon=True, name="metrics-scraper")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    def save(self, path) -> None:
        """Write the samples to `path`. If the file already exists (a resumed run), the new
        samples are appended to the earlier ones instead of replacing them; `session` numbers
        each runner invocation (0 = first) so the gap between sessions stays visible."""
        if not self.rows:
            return
        from pathlib import Path

        import pandas as pd
        path = Path(path)
        new = pd.DataFrame(self.rows)
        if path.exists():
            old = pd.read_parquet(path)
            if "session" not in old.columns:
                old["session"] = 0
            new["session"] = int(old["session"].max()) + 1
            new = pd.concat([old, new], ignore_index=True)
        else:
            new["session"] = 0
        tmp = path.with_suffix(path.suffix + ".tmp")
        new.to_parquet(tmp, index=False)
        tmp.replace(path)
