"""Shared helpers for the v13 scripts (Sec. 4.5 reproduction)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def load_reader(model: str = MODEL, device: str = "cuda", dtype: str = "bfloat16", grad_ckpt: bool = False):
    """(VisionReader, model). The reader is frozen; gradient checkpointing (use_reentrant=False) for training."""
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from vagent.k16r.reader import VisionReader
    dt = getattr(torch, dtype)
    if model.startswith("tiny:"):   # CPU tests only: tests/k16r_tiny.py (random tiny Qwen3-VL, no download)
        sys.path.insert(0, str(ROOT / "tests"))
        import k16r_tiny as T
        proc = T.processor()
        m = T.model(proc.tokenizer, layers=int(model.split(":")[1] or 4)).to(device)
        if grad_ckpt:
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return VisionReader(m, proc, device=device, dtype=torch.float32), m
    m = Qwen3VLForConditionalGeneration.from_pretrained(model, dtype=dt).to(device).eval()
    if grad_ckpt:
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.config.use_cache = False
    proc = AutoProcessor.from_pretrained(model)
    return VisionReader(m, proc, device=device, dtype=dt), m


def jsonl_append(path, row: dict):
    with open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def env_info() -> dict:
    import platform
    info = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    try:
        import torch
        import transformers
        info.update(torch=torch.__version__, transformers=transformers.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except Exception:
        pass
    return info


def git_rev() -> str | None:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def deck_order(names, seed: int) -> list[str]:
    """sorted(names), shuffled with random.Random(seed)."""
    import random
    out = sorted(names)
    random.Random(seed).shuffle(out)
    return out


class Timer:
    def __init__(self, sync: bool = True):
        self.sync = sync

    def __enter__(self):
        self._sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self._sync()
        self.s = time.perf_counter() - self.t0

    def _sync(self):
        if self.sync:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception:
                pass
