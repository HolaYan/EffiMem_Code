"""TRACE layout prior, harness side (2026-10-30): a process-wide client of vagent/trace/layout_worker.py, which runs
OmniParser-v2 icon_detect in its own environment (.venv-omni). Results are cached on disk by the SHA-1 of the image
bytes (data/_trace_layout/<sha1>.json), so a page rendered again or a screenshot seen by another run is detected once.

  boxes(path) -> (w, h, [[x1, y1, x2, y2, E], ...])   E = the box energy of TRACE App. A.2
`stub` mode (tests): no detector, no boxes (TRACE then runs without a prior, as for an image without detections).
"""
from __future__ import annotations

import hashlib
import os
import json
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "_trace_layout"
OMNI_PY = Path(os.environ.get("OMNI_PY", ROOT / ".venv-omni" / "bin" / "python"))
OMNI_WEIGHTS = "microsoft/OmniParser-v2.0"


def _sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class LayoutClient:
    def __init__(self, mode: str = "omniparser", cache_dir: Path = CACHE, python: Path = OMNI_PY):
        self.mode, self.cache_dir, self.python = mode, Path(cache_dir), Path(python)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.proc = None
        self.n_detect = self.n_cached = self.n_error = 0

    def _start(self):
        from huggingface_hub import hf_hub_download
        weights = hf_hub_download(OMNI_WEIGHTS, "icon_detect/model.pt")
        worker = Path(__file__).with_name("layout_worker.py")
        self.proc = subprocess.Popen([str(self.python), "-I", str(worker), weights], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)

    def boxes(self, path: str) -> tuple[int, int, list]:
        if self.mode == "stub":
            from PIL import Image
            with Image.open(path) as im:
                return im.size[0], im.size[1], []
        key = _sha1(path)
        f = self.cache_dir / f"{key}.json"
        if f.exists():
            d = json.loads(f.read_text())
            with self.lock:
                self.n_cached += 1
            return d["w"], d["h"], d["boxes"]
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self.proc.stdin.write(json.dumps({"path": str(path)}) + "\n")
            self.proc.stdin.flush()
            d = json.loads(self.proc.stdout.readline())
            if "error" in d:
                self.n_error += 1
                raise RuntimeError(f"TRACE layout worker failed on {path}: {d['error']}")
            self.n_detect += 1
        tmp = f.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"w": d["w"], "h": d["h"], "boxes": d["boxes"]}))
        tmp.replace(f)
        return d["w"], d["h"], d["boxes"]

    def stats(self) -> dict:
        return {"mode": self.mode, "n_detect": self.n_detect, "n_cached": self.n_cached, "n_error": self.n_error}


_CLIENTS: dict = {}
_CLOCK = threading.Lock()


def get_layout(mode: str = "omniparser") -> LayoutClient:
    with _CLOCK:
        if mode not in _CLIENTS:
            _CLIENTS[mode] = LayoutClient(mode)
        return _CLIENTS[mode]
