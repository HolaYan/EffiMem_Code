"""Run-directory writer (docs/agent-runtime-architecture.md §6.5)."""
from __future__ import annotations

import copy
import functools
import gzip
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from vagent.core.types import EpisodeRecord


def sanitize_request(req: dict) -> dict:
    """Replace inline base64 images with a short hash reference (never store base64)."""
    req = copy.deepcopy(req)
    for m in req.get("messages", []):
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if p.get("type") == "image_url":
                    url = p["image_url"].get("url", "")
                    if url.startswith("data:"):
                        p["image_url"]["url"] = "data:sha1=" + hashlib.sha1(url.encode()).hexdigest()
    return req


class Recorder:
    def __init__(self, run_dir: str | Path, save_requests: bool = True):
        self.run_dir = Path(run_dir)
        self.save_requests = save_requests
        for sub in ("episodes", "requests", "media"):
            (self.run_dir / sub).mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.calls_path = self.run_dir / "calls.jsonl"

    # ---- calls -------------------------------------------------------------------------------
    def record_call(self, row: dict, request: dict | None = None, response: dict | None = None) -> None:
        line = json.dumps(row, default=str)
        with self._lock:
            with open(self.calls_path, "a") as f:
                f.write(line + "\n")
        if self.save_requests and request is not None:
            # one gzip pack per episode (2026-11-01: one file per call exhausted the scratch inode quota); each
            # record is its own gzip member, so appending is safe and gzip.open reads the concatenation
            rec = json.dumps({"call_id": row["call_id"], "request": sanitize_request(request), "response": response},
                             default=str, separators=(",", ":"))
            path = request_pack(self.run_dir, row.get("episode_id"))
            with self._lock:
                with open(path, "ab") as f:
                    f.write(gzip.compress((rec + "\n").encode(), compresslevel=6))

    # ---- memory log (memory/<episode>.jsonl, one record per agent call) -----------------------------
    def record_memory(self, episode_id: str, rec: dict) -> None:
        d = self.run_dir / "memory"
        d.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, default=str, separators=(",", ":"))
        with self._lock:
            with open(d / f"{_safe(episode_id)}.jsonl", "a") as f:
                f.write(line + "\n")

    def load_memory(self, episode_id: str | None = None) -> dict[str, list[dict]]:
        """Records with delta logs already expanded to full per-call states."""
        from vagent.memory.log import expand_records
        d = self.run_dir / "memory"
        out: dict[str, list[dict]] = {}
        if not d.exists():
            return out
        for p in sorted(d.glob("*.jsonl")):
            if episode_id is not None and p.stem != _safe(episode_id):
                continue
            with open(p) as f:
                out[p.stem] = expand_records([json.loads(l) for l in f if l.strip()])
        return out

    def load_calls(self) -> list[dict]:
        if not self.calls_path.exists():
            return []
        with open(self.calls_path) as f:
            return [json.loads(l) for l in f if l.strip()]

    # ---- episodes ----------------------------------------------------------------------------
    def episode_path(self, episode_id: str) -> Path:
        return self.run_dir / "episodes" / f"{_safe(episode_id)}.json"

    def write_episode(self, rec: EpisodeRecord | dict) -> None:
        d = rec.to_dict() if isinstance(rec, EpisodeRecord) else rec
        tmp = self.episode_path(d["episode_id"]).with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(d, f, default=str, indent=1)
        tmp.replace(self.episode_path(d["episode_id"]))

    def is_done(self, episode_id: str) -> bool:
        p = self.episode_path(episode_id)
        if not p.exists():
            return False
        try:
            return json.load(open(p)).get("status") == "done"
        except Exception:
            return False

    def load_episodes(self) -> list[dict]:
        out = []
        for p in sorted((self.run_dir / "episodes").glob("*.json")):
            try:
                out.append(json.load(open(p)))
            except Exception:
                pass
        return out

    def media_dir(self, episode_id: str) -> Path:
        d = self.run_dir / "media" / _safe(episode_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---- misc --------------------------------------------------------------------------------
    def write_json(self, name: str, obj: Any) -> None:
        with open(self.run_dir / name, "w") as f:
            json.dump(obj, f, indent=1, default=str)

    def finalize_calls(self) -> Path | None:
        rows = self.load_calls()
        if not rows:
            return None
        import pandas as pd
        out = self.run_dir / "calls.parquet"
        pd.DataFrame(rows).to_parquet(out, index=False)
        return out


# ---- recorded requests ------------------------------------------------------------------------------
def request_pack(run_dir: str | Path, episode_id: str | None) -> Path:
    return Path(run_dir) / "requests" / f"{_safe(episode_id or '_none')}.jsonl.gz"


@functools.lru_cache(maxsize=8)
def _call_episodes(run_dir: str, _mtime: float) -> dict[str, str]:
    out = {}
    p = Path(run_dir) / "calls.jsonl"
    if p.exists():
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                out[r["call_id"]] = r.get("episode_id")
    return out


@functools.lru_cache(maxsize=4)
def _pack(path: str, _mtime: float) -> dict[str, dict]:
    with gzip.open(path, "rt") as f:
        return {(r := json.loads(l))["call_id"]: r for l in f if l.strip()}


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return -1.0


def load_request(run_dir: str | Path, call_id: str, episode_id: str | None = None) -> dict | None:
    """{"request", "response"} of a recorded call, or None. Reads the per-episode pack, or a legacy requests/<call_id>.json."""
    run_dir = Path(run_dir)
    legacy = run_dir / "requests" / f"{call_id}.json"
    if legacy.exists():
        return json.load(open(legacy))
    if episode_id is None:
        episode_id = _call_episodes(str(run_dir), _mtime(run_dir / "calls.jsonl")).get(call_id)
    p = request_pack(run_dir, episode_id)
    if not p.exists():
        return None
    return _pack(str(p), _mtime(p)).get(call_id)


def iter_requests(run_dir: str | Path):
    """Every recorded {"call_id", "request", "response"} of a run (packs and legacy files)."""
    for p in sorted((Path(run_dir) / "requests").glob("*")):
        if p.name.endswith(".jsonl.gz"):
            with gzip.open(p, "rt") as f:
                for l in f:
                    if l.strip():
                        yield json.loads(l)
        elif p.suffix == ".json":
            yield {"call_id": p.stem, **json.load(open(p))}


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(s))
