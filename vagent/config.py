"""Run-config loading. A run yaml references a serve yaml and a dataset yaml (docs/agent-runtime-architecture.md §2.1)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

RUN_DEFAULTS: dict[str, Any] = {
    "backend": "openhands",
    "policy": "noop",
    "tool_mode": "native",
    "sampling": {"temperature": 0.0, "top_p": 1.0, "max_tokens": 1024, "seed": 0},
    "max_steps": 30,
    "max_consecutive_format_errors": 3,
    # after K consecutive format errors: False = the episode ends (format_error); True = replay envs record an
    # ERROR step and go on (official AndroTMem protocol; the v2-v5 runs of 2026-10-21..24 behaved as if True)
    "format_error_skip": False,
    "progress_record": False,   # every tool takes a required `progress` argument: the agent's running task record
    "merge_adjacent_roles": False,   # proxy merges adjacent same-role messages (readers with strict alternation, e.g. Gemma 3)
    "concurrency_per_replica": 8,
    "subset": {"limit": None, "ids": None, "seed": 0},
    "counter": {"type": "hf"},
    "image_transport": "file",
    "profiling": {"ledger_error_threshold": 0.01, "metrics_interval_s": 5.0,
                  "phash_max_distance": 6, "save_requests": True, "memory_log": "delta", "memory_log_keyframe": 50,
                  "sample_gpu": True, "gpu_interval_s": 1.0},
    "retries": {"max_retries": 3, "backoff_s": 1.0},
    "output_root": "runs",
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(p: str | os.PathLike, rel_to: Path) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(str(p))))
    if p.is_absolute():
        return p
    for base in (rel_to, REPO_ROOT, Path.cwd()):
        if (base / p).exists():
            return (base / p).resolve()
    return (REPO_ROOT / p).resolve()


def load_yaml(path: str | os.PathLike) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    """--set a.b.c=value (value parsed as yaml)."""
    cfg = copy.deepcopy(cfg)
    for ov in overrides or []:
        key, _, raw = ov.partition("=")
        val = yaml.safe_load(raw)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = val
    return cfg


def load_run_config(path: str | os.PathLike, overrides: list[str] | None = None) -> dict:
    path = Path(path).resolve()
    raw = apply_overrides(load_yaml(path), overrides)
    cfg = _deep_merge(RUN_DEFAULTS, raw)
    cfg["_path"] = str(path)
    for key in ("serve", "dataset"):
        ref = cfg.get(key)
        if isinstance(ref, str):
            sub_path = _resolve(ref, path.parent)
            sub = load_yaml(sub_path)
            sub["_path"] = str(sub_path)
            cfg[key] = sub
        # allow `--set dataset.xxx=` style overrides on the referenced file
        sub_over = raw.get(f"{key}_overrides") or {}
        cfg[key] = _deep_merge(cfg[key], sub_over)
    return cfg


def config_hash(cfg: dict) -> str:
    blob = json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")},
                      sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def replica_urls(serve_cfg: dict) -> list[str]:
    host = serve_cfg.get("host", "127.0.0.1")
    urls = serve_cfg.get("replica_urls")
    if urls:
        return list(urls)
    return [f"http://{host}:{r['port']}" for r in serve_cfg["replicas"]]
