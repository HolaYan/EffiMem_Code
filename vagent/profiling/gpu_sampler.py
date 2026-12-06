"""GPU memory / utilization sampler (v8, 2026-10-26; paper-draft efficiency protocol).

Samples `nvidia-smi` at a fixed interval in a daemon thread and writes rows {t, gpu, mem_used_mib,
mem_total_mib, util_pct} to `gpu_samples.parquet` in the run directory. The per-task peak in
vagent.profiling.resources is the max over the task's [t_start, t_end] window of the SUM over the job's
GPUs at the same sample (never a sum of per-GPU peaks taken at different times).

Scope: `memory.used` is the device-level allocation of every process on the GPU (the vLLM server with its
weights, preallocated KV arena, visual caches and activations; the harness itself holds no GPU memory).
With a fixed `gpu-memory-utilization` arena the value is nearly constant across tasks; that is the honest
readout the protocol asks for ("a fixed preallocated arena can leave GPU usage unchanged"). Active KV comes
from the vLLM metrics scraper, not from here.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
import time

QUERY = "index,memory.used,memory.total,utilization.gpu"


def available() -> bool:
    return shutil.which("nvidia-smi") is not None


def sample_once(t: float | None = None) -> list[dict]:
    """One nvidia-smi query -> one row per visible GPU. Returns [] (never raises) when nvidia-smi fails."""
    t = time.time() if t is None else t
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except Exception:
        return []
    return parse_csv(out, t)


def parse_csv(text: str, t: float) -> list[dict]:
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            rows.append({"t": t, "gpu": int(parts[0]), "mem_used_mib": float(parts[1]),
                         "mem_total_mib": float(parts[2]), "util_pct": float(parts[3])})
        except ValueError:
            continue
    return rows


class GpuSampler:
    def __init__(self, interval_s: float = 1.0):
        self.interval_s = float(interval_s)
        self.rows: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "GpuSampler":
        if not available():
            return self

        def loop():
            while not self._stop.is_set():
                self.rows.extend(sample_once())
                self._stop.wait(self.interval_s)
        self._thread = threading.Thread(target=loop, daemon=True, name="gpu-sampler")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=15)

    def save(self, path) -> None:
        """Append-on-resume parquet, same convention as MetricsScraper.save (a `session` column)."""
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
