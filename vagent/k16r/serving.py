"""Serving-side pieces for the vLLM measurement (plan-v13 E3; same quantities as the main paper's Tab. 2 / 21).

The vLLM server holds the frozen Qwen3-VL-8B. The client holds only what the method adds next to it: the vision tower
of the same checkpoint (to produce native / k16 / k16R features), the residual module, and (in its own process)
ColQwen2. Requests:
  * full: every page as a raw image (data URL), vLLM encodes it - the reference;
  * any other condition: every page as an `image_embeds` part (vLLM does not accept raw images next to embeds in one
    request): retired pages [16, 4d] with grid (1, 8, 8), restored and window pages their native features and grid.
    Format: vagent/trace/transport.embeds_part (verified on vLLM 0.30 with --enable-mm-embeds).
The text is the same chat as the HF reader (vagent/k16r/data.messages), with each {"type": "image"} replaced by the
page's part.

Measured per request: wall latency; usage.prompt_tokens and prompt_tokens_details.cached_tokens (uncached work
U = prompt - cached); the peak of vLLM's kv_cache_usage gauge while the request runs (polled from /metrics),
times the KV pool size (vllm:cache_config_info) = resident KV tokens.
"""
from __future__ import annotations

import base64
import io
import threading
import time

import torch

from vagent.k16r import data as D
from vagent.k16r.reader import Page, encode_pages_with, set_pixel_limits


class VisionTower:
    """Only `model.visual.*` of the checkpoint (~1.2 GB in bf16) + its image processor."""

    def __init__(self, model_path: str, device: str = "cuda", dtype=torch.bfloat16, min_pixels: int = D.MIN_PIXELS,
                 max_pixels: int = D.MAX_PIXELS, chunk: int = 4):
        self.device, self.dtype, self.chunk = device, dtype, chunk
        if model_path.startswith("tiny:"):     # CPU tests
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
            import k16r_tiny as T
            self.visual = T.model(T.tokenizer(), layers=int(model_path.split(":")[1] or 4)).model.visual.to(device)
            self.ip = T.image_processor()
            self.dtype = torch.float32
        else:
            from transformers import AutoConfig, AutoImageProcessor
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

            from vagent.vision.features import load_prefixed
            cfg = AutoConfig.from_pretrained(model_path)
            self.visual = Qwen3VLVisionModel._from_config(cfg.vision_config, dtype=dtype)
            self.visual.load_state_dict(load_prefixed(model_path, "model.visual."), strict=True)
            self.visual = self.visual.to(device).eval()
            self.ip = AutoImageProcessor.from_pretrained(model_path)
        for p in self.visual.parameters():
            p.requires_grad_(False)
        set_pixel_limits(self.ip, min_pixels, max_pixels)

    def encode(self, pages: list) -> list[Page]:
        return encode_pages_with(self.visual, self.ip, pages, self.device, self.dtype, self.chunk)


def image_url_part(b: bytes) -> dict:
    from PIL import Image
    with Image.open(io.BytesIO(b)) as im:
        fmt = (im.format or "PNG").lower()
    mime = "jpeg" if fmt in ("jpeg", "jpg", "mpo") else fmt
    return {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{base64.b64encode(b).decode()}"}}


def embeds_part(feats: torch.Tensor, grid) -> dict:
    from vagent.trace.transport import embeds_part as ep
    return ep(feats.detach().to("cpu"), tuple(int(x) for x in grid))


def request_messages(question: str, n: int, texts: dict, parts: list) -> list:
    """data.messages with each page's {"type": "image"} replaced by parts[j]."""
    msgs = D.messages(question, n, texts)
    j = 0
    for m in msgs:
        if isinstance(m["content"], list):
            for i, c in enumerate(m["content"]):
                if c.get("type") == "image":
                    m["content"][i] = parts[j]
                    j += 1
    assert j == n, (j, n)
    return msgs


class KVPoller:
    """Polls /metrics while a request runs; `peak` = max kv_cache_usage (fraction of the pool)."""

    def __init__(self, base_url: str, interval_s: float = 0.02, get=None):
        self.url = base_url.rstrip("/") + "/metrics"
        self.interval_s = interval_s
        self.get = get

    def capacity(self) -> dict:
        from vagent.profiling.metrics_scraper import parse_cache_config
        return parse_cache_config(self._get()) or {}

    def _get(self) -> str:
        if self.get is not None:
            return self.get(self.url)
        import httpx
        return httpx.get(self.url, timeout=5).text

    def run(self, fn):
        """(fn(), peak usage) with polling in a background thread for the duration of fn()."""
        from vagent.profiling.metrics_scraper import parse_prometheus
        stop, peak = threading.Event(), [0.0]

        def loop():
            while not stop.is_set():
                try:
                    peak[0] = max(peak[0], parse_prometheus(self._get()).get("kv_cache_usage", 0.0))
                except Exception:
                    pass
                stop.wait(self.interval_s)

        th = threading.Thread(target=loop, daemon=True)
        th.start()
        try:
            out = fn()
        finally:
            stop.set()
            th.join(timeout=2)
        try:   # one last sample after completion (blocks of a finished request may still be held briefly)
            peak[0] = max(peak[0], parse_prometheus(self._get()).get("kv_cache_usage", 0.0))
        except Exception:
            pass
        return out, peak[0]


def chat(base_url: str, served_model: str, msgs: list, max_tokens: int = 128, post=None) -> tuple[dict, float]:
    """(response json, wall seconds). Greedy (temperature 0), seed 0."""
    body = {"model": served_model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0,
            "seed": 0}
    t0 = time.perf_counter()
    if post is not None:
        r = post(base_url.rstrip("/") + "/v1/chat/completions", body)
    else:
        import httpx
        resp = httpx.post(base_url.rstrip("/") + "/v1/chat/completions", json=body, timeout=600)
        resp.raise_for_status()
        r = resp.json()
    return r, time.perf_counter() - t0


def usage_tokens(r: dict) -> tuple[int, int, int]:
    """(prompt tokens, cached prompt tokens, completion tokens)."""
    u = r.get("usage") or {}
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return int(u.get("prompt_tokens") or 0), int(cached), int(u.get("completion_tokens") or 0)
