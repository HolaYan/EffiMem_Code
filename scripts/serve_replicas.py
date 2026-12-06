#!/usr/bin/env python
"""Launch one vLLM server per GPU group from a serve yaml (docs/agent-runtime-architecture.md §3).

    python scripts/serve_replicas.py configs/serve/qwen3vl8b_dev.yaml            # print commands
    python scripts/serve_replicas.py configs/serve/qwen3vl8b_dev.yaml --launch   # start them (nohup, logs/)
    python scripts/serve_replicas.py configs/serve/qwen3vl8b_dev.yaml --job-copy # print the path of a copy
                                                                                 # with ports unique to this job

Several Slurm jobs can land on one node. With fixed ports (every config used 8001) the second job's
server could not bind, its health check passed against the FIRST job's server, and its runs silently
used that server (2026-10-07/08: shared prefix cache and load; a 32B job got 404 on every call).
So: --launch refuses a port that is already in use, and --job-copy gives each job its own ports.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vagent.config import load_yaml  # noqa: E402


def commands(cfg: dict) -> list[tuple[dict, str]]:
    out = []
    for r in cfg["replicas"]:
        args = ["vllm", "serve", cfg["model"], "--host", cfg.get("host", "127.0.0.1"), "--port", str(r["port"]),
                "--served-model-name", cfg.get("served_model_name", cfg["model"]),
                "--tensor-parallel-size", str(cfg.get("tensor_parallel_size", len(r["gpus"]) or 1))]
        for k, v in (cfg.get("args") or {}).items():
            if v is True:
                args.append(f"--{k}")
            elif v is not False and v is not None:
                args += [f"--{k}", str(v)]
        if cfg.get("mm_processor_kwargs"):
            args += ["--mm-processor-kwargs", json.dumps(cfg["mm_processor_kwargs"])]
        if cfg.get("limit_mm_per_prompt"):
            args += ["--limit-mm-per-prompt", json.dumps(cfg["limit_mm_per_prompt"])]
        if cfg.get("allowed_local_media_path"):
            args += ["--allowed-local-media-path", os.path.abspath(os.path.expandvars(cfg["allowed_local_media_path"]))]
        env = {"CUDA_VISIBLE_DEVICES": ",".join(map(str, r["gpus"]))}
        out.append((env, " ".join(shlex.quote(a) for a in args)))
    return out


def port_free(host: str, port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def job_copy(serve_yaml: str, log_dir: str = "logs") -> str:
    """Write <log_dir>/serve_<job>.yaml: the serve yaml with ports unique to this Slurm job (and free now)."""
    import yaml
    raw = yaml.safe_load(open(serve_yaml))
    job = int(os.environ.get("SLURM_JOB_ID", os.getpid()))
    host = raw.get("host", "127.0.0.1")
    n = len(raw["replicas"])
    base = 20000 + (job * 8) % 40000                # spread jobs over 20000-59999
    for _ in range(500):
        ports = [base + i for i in range(n)]
        if all(port_free(host, p) for p in ports):
            break
        base = 20000 + (base - 20000 + 8) % 40000
    else:
        raise SystemExit("no free port block found")
    for r, p in zip(raw["replicas"], ports):
        r["port"] = p
    raw["_job_copy_of"] = serve_yaml
    out = Path(log_dir) / f"serve_{os.environ.get('SLURM_JOB_ID', 'local')}.yaml"
    out.parent.mkdir(exist_ok=True)
    yaml.safe_dump(raw, open(out, "w"), sort_keys=False)
    return str(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("serve_yaml")
    ap.add_argument("--launch", action="store_true")
    ap.add_argument("--job-copy", action="store_true")
    ap.add_argument("--log-dir", default="logs")
    a = ap.parse_args()
    if a.job_copy:
        print(job_copy(a.serve_yaml, a.log_dir))
        return
    cfg = load_yaml(a.serve_yaml)
    if a.launch:  # never share a node-local port with another job's server
        busy = [r["port"] for r in cfg["replicas"] if not port_free(cfg.get("host", "127.0.0.1"), int(r["port"]))]
        if busy:
            sys.exit(f"!!! port(s) {busy} already in use on this node (another job's server?); refusing to "
                     f"launch, or this job would talk to that server. Use --job-copy ports.")
    if str(cfg.get("vllm_version", "")).startswith("PIN"):
        print("WARNING: vllm_version is not pinned in", a.serve_yaml, file=sys.stderr)
    Path(a.log_dir).mkdir(exist_ok=True)
    for env, cmd in commands(cfg):
        line = " ".join(f"{k}={v}" for k, v in env.items()) + " " + cmd
        print(line)
        if a.launch:
            port = cmd.split("--port ")[1].split()[0]
            job = os.environ.get("SLURM_JOB_ID")
            log = open(Path(a.log_dir) / (f"vllm_{job}_{port}.log" if job else f"vllm_{port}.log"), "a")
            subprocess.Popen(cmd, shell=True, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
    if a.launch:
        print(f"launched; logs in {a.log_dir}/ . Then: python scripts/healthcheck.py --serve {a.serve_yaml}")


if __name__ == "__main__":
    main()
