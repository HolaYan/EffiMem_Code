"""Runner (docs/agent-runtime-architecture.md §2, §8): dataset adapter -> env -> AgentBackend, all traffic via the egress proxy.

    python -m vagent.runner run   --config configs/runs/mmlb_doc_dev.yaml [--set subset.limit=10]
    python -m vagent.runner run   --config ... --resume <run_id>       # skip finished episodes
    python -m vagent.runner score --run-dir runs/<run_id>               # re-score only
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import logging
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

import vagent
from vagent.config import REPO_ROOT, config_hash, load_run_config, replica_urls
from vagent.core.backends.base import make_backend
from vagent.core.llm import EgressProxy, EpisodeCtx, sticky_replica
from vagent.core.types import EpisodeRecord, LLMConfig, Termination
from vagent.datasets import get_adapter
from vagent.datasets.base import ScoreContext
from vagent.memory.log import MemoryLog
from vagent.memory.protocol_policies import make_policy
from vagent.profiling import checks
from vagent.profiling.counters import build_counter
from vagent.profiling.ledger import PromptLedger
from vagent.profiling.metrics_scraper import MetricsScraper
from vagent.profiling.recorder import Recorder
from vagent.profiling.registry import SegmentRegistry

log = logging.getLogger("vagent")


def _git_commit() -> str | None:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return None


def _file_sha(path) -> str | None:
    import hashlib
    try:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _pkg(name: str) -> str | None:
    try:
        return md.version(name)
    except Exception:
        return None


def _memory_log_mode(v) -> str | None:
    """profiling.memory_log: "delta" (default; also true), "full", or false/"off" to disable."""
    if v in (False, None, "off", "none"):
        return None
    if v in (True, "delta"):
        return "delta"
    if v == "full":
        return "full"
    raise ValueError(f"profiling.memory_log must be delta|full|false, got {v!r}")


def build_manifest(cfg: dict, counter, replicas: list[str], adapter) -> dict:
    server_versions = []
    for r in replicas:
        try:
            server_versions.append(httpx.get(r.rstrip("/") + "/version", timeout=5).json())
        except Exception as e:
            server_versions.append({"error": repr(e)[:100]})
    ds = cfg["dataset"]
    data_files = {k: ds[k] for k in ("gt_file", "annotations", "questions_file", "samples_file") if isinstance(ds.get(k), str)}
    if ds.get("root") and ds.get("samples_file", "samples.json"):
        data_files.setdefault("samples_file", str(Path(ds["root"]) / ds.get("samples_file", "samples.json")))
    return {
        "vagent_version": vagent.__version__, "git_commit": _git_commit(),
        "packages": {p: _pkg(p) for p in ("openhands-sdk", "litellm", "transformers", "torch", "vllm")},
        "server_versions": server_versions, "replicas": replicas,
        "serve": {k: v for k, v in cfg["serve"].items() if not k.startswith("_")},
        "dataset": {k: v for k, v in ds.items() if not k.startswith("_")},
        "dataset_verified": adapter.verified,
        "data_file_sha1": {k: _file_sha(v) for k, v in data_files.items()},
        "run": {k: v for k, v in cfg.items() if k not in ("serve", "dataset") and not k.startswith("_")},
        "counter": counter.describe(), "config_hash": config_hash(cfg), "started_at": time.time(),
        "config_path": cfg.get("_path"),
    }


def _kv_cache_with_bytes(kv_cache: list[dict], serve: dict) -> tuple[list[dict], dict]:
    """Add the model's KV bytes/token (from config.json) and the pool size in GB per replica.
    Returns (per-replica KV pool info, model KV geometry)."""
    from vagent.profiling.kv import kv_model_info
    dtype = next((r.get("cache_dtype") for r in kv_cache if r.get("cache_dtype")), None)
    dtype = dtype or (serve.get("args") or {}).get("kv-cache-dtype") or "auto"
    info = kv_model_info(serve.get("model", ""), dtype)
    out = []
    for r in kv_cache:
        r = {**r, "kv_bytes_per_token": info.get("kv_bytes_per_token")}
        if r.get("kv_capacity_tokens") and r["kv_bytes_per_token"]:
            r["kv_capacity_gb"] = round(r["kv_capacity_tokens"] * r["kv_bytes_per_token"] / 1e9, 3)
        out.append(r)
    return out, info


def run(cfg: dict, resume: str | None = None, do_score: bool = True) -> Path:
    serve = cfg["serve"]
    name = cfg.get("name", "run") + (f"_{cfg['run_tag']}" if cfg.get("run_tag") else "")  # run_tag: e.g. probe / c4
    run_id = resume or f"{name}_{time.strftime('%Y%m%d-%H%M%S')}_{config_hash(cfg)}"
    run_dir = (REPO_ROOT / cfg["output_root"] if not Path(cfg["output_root"]).is_absolute()
               else Path(cfg["output_root"])) / run_id
    recorder = Recorder(run_dir, save_requests=cfg["profiling"].get("save_requests", True))
    counter = build_counter(cfg["counter"], serve)
    ledger = PromptLedger(counter, phash_max_distance=cfg["profiling"]["phash_max_distance"],
                          error_threshold=cfg["profiling"]["ledger_error_threshold"])
    replicas = replica_urls(serve)
    served = serve.get("served_model_name") or serve["model"]
    proxy = EgressProxy(replicas, served, recorder, ledger, sampling=cfg["sampling"],
                        max_retries=cfg["retries"]["max_retries"], backoff_s=cfg["retries"]["backoff_s"],
                        merge_adjacent_roles=bool(cfg.get("merge_adjacent_roles"))).start()
    scraper = MetricsScraper(replicas, cfg["profiling"]["metrics_interval_s"])
    if cfg["profiling"].get("scrape_metrics", True):
        scraper.start()
    from vagent.profiling.gpu_sampler import GpuSampler   # v8: per-task GPU peaks (efficiency protocol)
    gpu_sampler = GpuSampler(cfg["profiling"].get("gpu_interval_s", 1.0))
    if cfg["profiling"].get("sample_gpu", True):
        gpu_sampler.start()
    adapter = get_adapter(cfg["dataset"], cfg)
    samples = adapter.load(cfg["subset"])
    kv_cache, kv_model = _kv_cache_with_bytes(scraper.kv_cache_info(), serve)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        manifest = build_manifest(cfg, counter, replicas, adapter)
        manifest["kv_cache"], manifest["kv_model"] = kv_cache, kv_model
        recorder.write_json("manifest.json", manifest)
    else:  # resume: keep the original manifest, record this session (the server may have restarted)
        manifest = json.loads(manifest_path.read_text())
        manifest.setdefault("resumed_sessions", []).append(
            {"started_at": time.time(), "git_commit": _git_commit(), "kv_cache": kv_cache, "kv_model": kv_model})
        recorder.write_json("manifest.json", manifest)
    backend = make_backend(cfg["backend"], cfg)
    conc = int(cfg["concurrency_per_replica"])
    sems = [threading.Semaphore(conc) for _ in replicas]
    log.info("run %s: %d samples, backend=%s policy=%s replicas=%d x conc %d", run_id, len(samples),
             backend.name, cfg["policy"], len(replicas), conc)

    mem_mode = _memory_log_mode(cfg["profiling"].get("memory_log", "delta"))
    mem_keyframe = int(cfg["profiling"].get("memory_log_keyframe", 50))

    def run_one(sample):
        eid = f"{adapter.name}__{sample.id}"
        if recorder.is_done(eid):
            return
        rep = sticky_replica(eid, len(replicas))
        with sems[rep]:
            registry = SegmentRegistry(eid)
            env = policy = None
            ctx = proxy.register_episode(EpisodeCtx(eid, rep, registry, backend.name))
            t0 = time.time()
            try:
                env = adapter.make_env(sample, eid, registry, recorder.media_dir(eid))
                policy = make_policy(cfg["policy"], env, cfg.get("policy_cfg"))
                if getattr(policy, "needs_aux_llm", False):  # memory maintenance calls: own usage_id, own bill
                    policy.set_aux_llm(proxy.url_for(eid, getattr(policy, "aux_usage", "condenser")), served)
                if hasattr(policy, "episode_ctx"):           # policies that read the last agent call (rehearsal)
                    policy.episode_ctx = ctx
                env.extra_tools = list(policy.tools())
                env.progress_record = bool(cfg.get("progress_record"))
                if env.progress_record:
                    from vagent.core.prompts import PROGRESS_RECORD
                    env.system_prompt = (env.system_prompt or "") + PROGRESS_RECORD
                if cfg.get("probe"):
                    from vagent.eval.probe import make_script
                    ctx.script = make_script(cfg["probe"], env, sample, eid)
                ctx.injected_texts = (tuple(backend.injected_texts) + tuple(policy.injected_texts)
                                      + tuple(getattr(env, "injected_texts", ())))
                ctx.expected_ids_fn = policy.expected_contents
                ctx.request_transform = getattr(policy, "transform_request", None)
                ctx.forced_tool_fn = lambda env=env: getattr(env, "forced_tool", None)
                if mem_mode:
                    ctx.memory_fn = policy.memory_view
                    ctx.memory_log = MemoryLog(eid, policy.name, mode=mem_mode, keyframe_every=mem_keyframe)
                llm_cfg = LLMConfig(base_url=proxy.url_for(eid), model=served, tool_mode=cfg["tool_mode"],
                                    max_steps=adapter.max_steps(sample, cfg["max_steps"]),
                                    max_consecutive_format_errors=cfg["max_consecutive_format_errors"])
                rec = backend.run_episode(env, env.all_tools(), policy, llm_cfg, recorder)
            except Exception:
                rec = EpisodeRecord(eid, sample.id, adapter.name, backend.name, cfg["policy"], status="failed",
                                    terminated_by=Termination.ERROR, error=traceback.format_exc()[-2000:])
                if env is not None:
                    rec.prediction, rec.steps = env.prediction, list(env.log)
            finally:
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        log.exception("env.close failed")
            if ctx.overflow:
                rec.terminated_by = Termination.CONTEXT_OVERFLOW
                rec.extra["overflow_detail"] = ctx.overflow_detail
                rec.extra["overflow_step"] = registry.current_step
            if env is not None:
                rec.extra.update({k: v for k, v in env.info.items() if k not in ("sample_id", "dataset")})
            rec.extra.update({"length": adapter.length_of(sample), "replica": rep, "n_proxy_calls": ctx.n_calls})
            if ctx.script is not None:
                rec.extra["probe"] = ctx.script.summary()
            if ctx.memory_log is not None:
                rec.extra["memory_log"] = ctx.memory_log.summary()
            rec.wall_s = time.time() - t0
            rec.extra["t_start"], rec.extra["t_end"] = t0, time.time()   # v8: task window for GPU / KV peaks
            if policy is not None:   # v8: controller overhead = time inside the context policy (condense)
                rec.extra["controller_s"] = float(getattr(policy, "controller_s", 0.0))
                rec.extra["controller_calls"] = int(getattr(policy, "controller_calls", 0))
            recorder.write_episode(rec)
            proxy.episodes.pop(eid, None)
            log.info("episode %s -> %s (%d calls, %.1fs)", eid, rec.terminated_by, ctx.n_calls, rec.wall_s)

    try:
        with ThreadPoolExecutor(max_workers=max(1, conc * len(replicas))) as ex:
            list(ex.map(run_one, samples))
        if do_score:
            score_run(run_dir, cfg, adapter=adapter, proxy=proxy, samples=samples, recorder=recorder)
    finally:
        scraper.stop()
        scraper.save(run_dir / "server_metrics.parquet")  # appends on resume, never overwrites
        gpu_sampler.stop()
        gpu_sampler.save(run_dir / "gpu_samples.parquet")
        recorder.finalize_calls()
        proxy.stop()
    write_summary(run_dir)
    return run_dir


def write_summary(run_dir: Path) -> None:
    """summary.json (CIs, cache attribution, KV footprint); never fails the run."""
    try:
        from vagent.profiling.run_summary import summarize_run
        summarize_run(run_dir)
    except Exception:
        log.exception("summary.json failed for %s", run_dir)


def score_run(run_dir: Path, cfg: dict, adapter=None, proxy=None, samples=None, recorder=None) -> dict:
    recorder = recorder or Recorder(run_dir)
    adapter = adapter or get_adapter(cfg["dataset"], cfg)
    own_proxy = None
    if proxy is None:  # re-scoring: LLM-based extractors still go through a (ledger-less) proxy
        serve = cfg["serve"]
        own_proxy = proxy = EgressProxy(replica_urls(serve), serve.get("served_model_name") or serve["model"],
                                        recorder, None, sampling=cfg["sampling"]).start()
    samples = samples if samples is not None else adapter.load(cfg["subset"])
    by_id = {s.id: s for s in samples}
    eps = [e for e in recorder.load_episodes() if e.get("sample_id") in by_id]
    for e in eps:  # adapters read a few env.info fields from extra
        e.setdefault("extra", {})
    try:
        metrics = adapter.score(eps, ScoreContext(Path(run_dir), recorder, proxy, by_id))
    finally:
        if own_proxy is not None:
            own_proxy.stop()
    for e in eps:
        recorder.write_episode(e)
    calls = recorder.load_calls()
    out = {"dataset": adapter.name, "verified": adapter.verified, "metrics": metrics,
           "health": checks.summarize(calls, eps), "n_episodes": len(eps),
           "n_failed": sum(1 for e in eps if e.get("status") != "done")}
    recorder.write_json("scores.json", out)
    with open(Path(run_dir) / "predictions.jsonl", "w") as f:
        for e in eps:
            row = {"sample_id": e["sample_id"], "prediction": e.get("prediction"),
                   "score": e.get("score"), "terminated_by": e.get("terminated_by")}
            if "score_raw" in e:
                row["score_raw"] = e["score_raw"]
            f.write(json.dumps(row, default=str) + "\n")
    return out


MAX_CALL_ERROR_SHARE = 0.10  # above this the run is reported invalid (exit code 3)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--set", action="append", default=[], help="override, e.g. subset.limit=10")
    r.add_argument("--resume", default=None)
    r.add_argument("--no-score", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--config", default=None, help="defaults to the manifest's config path")
    s.add_argument("--set", action="append", default=[])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "run":
        cfg = load_run_config(args.config, args.set)
        out = run(cfg, resume=args.resume, do_score=not args.no_score)
        print(out)
        sp = Path(out) / "scores.json"
        if sp.exists():  # fail loudly: a run whose LLM calls mostly failed must not look "completed"
            share = (json.load(open(sp)).get("health") or {}).get("call_error_share") or 0.0
            if share > MAX_CALL_ERROR_SHARE:
                print(f"!!! RUN INVALID: {share:.0%} of LLM calls failed (dead or foreign server?): {out}")
                raise SystemExit(3)
    else:
        run_dir = Path(args.run_dir)
        man = json.load(open(run_dir / "manifest.json"))
        cfg_path = args.config or man.get("config_path")
        if cfg_path is None:
            raise SystemExit("pass --config")
        cfg = load_run_config(cfg_path, args.set)
        print(json.dumps(score_run(run_dir, cfg), indent=1, default=str))
        write_summary(run_dir)


if __name__ == "__main__":
    main()
