"""Pooled visual features for the online harness (v9, 2026-10-27).

A history image held at a pooled level is sent to vLLM as an `image_embeds` part (vagent/trace/transport.py, the
format verified in G1): the Qwen3-VL vision tower of the SERVED checkpoint (merged vision LoRA, or the original
weights for condition A) encodes the original image, the four streams (base + 3 DeepStack) are pooled with the same
fixed operator as in training (vagent/vision/pooling.py) and concatenated to [k, 4 x d]; the grid is the pooled
grid (1, 2 h', 2 w'). Only the vision tower is loaded (`model.visual.*` tensors of the checkpoint), so the harness
needs ~1.3 GB of GPU memory next to the vLLM server. One provider per process (shared by all episodes), with a
lock around the GPU forward and an LRU of ready-to-send parts.

`ZeroFeatureProvider` (tests, mock server): zeros of the right shape, no model.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path

from vagent.core.vision import smart_resize
from vagent.trace.transport import drop_embeds_part, embeds_part
from vagent.vision.pooling import SCALE, pool_image, pooled_hw

TOKEN_PX = 32
MIN_K = 4                       # k * 32 * 32 >= min_pixels (3136): a smaller marker would be upscaled by the processor
EVICT_DELAY_S = 600.0           # file-referenced parts: unlink this long after the cache eviction
VISION_DEFAULTS = {"patch_size": 16, "merge_size": 2, "min_pixels": 3136, "max_pixels": 1003520}


def merged_grid(w: int, h: int, vision: dict | None = None) -> tuple[int, int]:
    """(h2, w2): merged token grid of an image of this size under the serve config's pixel limits."""
    v = {**VISION_DEFAULTS, **(vision or {})}
    f = v["patch_size"] * v["merge_size"]
    rh, rw = smart_resize(h, w, f, v["min_pixels"], v["max_pixels"])
    return rh // f, rw // f


def pooled_grid(w: int, h: int, scale: int, vision: dict | None = None) -> tuple[int, int, int] | None:
    """Grid (1, 2 h', 2 w') of the pooled image, or None if it would have fewer than MIN_K tokens."""
    h2, w2 = merged_grid(w, h, vision)
    hp, wp = pooled_hw(h2, w2, scale)
    if hp * wp < MIN_K:
        return None
    m = {**VISION_DEFAULTS, **(vision or {})}["merge_size"]
    return 1, m * hp, m * wp


def pooled_marker(src_image: str | Path, scale: int, vision: dict | None, dst: str | Path) -> tuple[int, int, int] | None:
    """Write the MARKER PNG of `src_image` pooled by `scale` to `dst` (the original resized to the pooled grid, 32 px
    per pooled token, so the ledger / tokenizer count exactly the pooled tokens) and return the pooled grid
    (1, 2 h', 2 w'); None when the level has fewer than MIN_K tokens (no marker written). Shared by hist_pool,
    hist_learned (compact: pool) and the label bank (v12, 2026-11-08)."""
    from PIL import Image
    dst = Path(dst)
    with Image.open(src_image) as im:
        w, h = im.size
        g = pooled_grid(w, h, scale, vision)
        if g is None:
            return None
        if not dst.exists():
            m = {**VISION_DEFAULTS, **(vision or {})}["merge_size"]
            hp, wp = g[1] // m, g[2] // m
            import os
            tmp = dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp.png")   # one writer per thread
            im.convert("RGB").resize((wp * TOKEN_PX, hp * TOKEN_PX), Image.LANCZOS).save(tmp)
            tmp.replace(dst)
    return g


def _file_path(url: str) -> str | None:
    if url.startswith("file://"):
        return url[len("file://"):]
    return None if url.startswith("data:") else url


def embed_messages(msgs: list[dict], marker_info: dict, provider, all_images: bool = False,
                   who: str = "pooled") -> tuple[list[dict], int, int]:
    """Egress of pooled history: every marker image part (its path in `marker_info`: path -> (source image, scale,
    grid)) becomes the `image_embeds` part of the source image pooled by `scale`. vLLM (chat_utils._resolve_items)
    refuses raw images and image_embeds in ONE request, so when a request holds at least one marker every other
    image in it (the current screen, full-level history, crops) is sent as its unpooled features too (scale 1,
    same vision tower). `all_images`: send every image as features even without a marker (label generation: every
    forward of a state family goes through the same path, so the embeds/raw offset cancels in the labels).
    Returns (messages, image parts replaced, markers among them); the input is not modified."""
    slots = []     # (message index, part index, source path, scale, marker grid | None)
    for i, m in enumerate(msgs):
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for j, p in enumerate(c):
            if not (isinstance(p, dict) and p.get("type") == "image_url"):
                continue
            path = _file_path(p["image_url"]["url"])
            if not path:
                raise ValueError(f"{who}: image part is not a file:// URL ({str(p['image_url']['url'])[:60]})")
            info = marker_info.get(path)
            slots.append((i, j, *info) if info is not None else (i, j, path, 1, None))
    n_pooled = sum(1 for s in slots if s[4] is not None)
    if not slots or (not n_pooled and not all_images):
        return msgs, 0, 0
    new_msgs = [dict(m) for m in msgs]
    for i, j, src, scale, grid in slots:
        part, g = provider.part(src, scale)
        if grid is not None and tuple(g) != tuple(grid):
            raise ValueError(f"{who}: pooled grid {g} of {src} x{scale} differs from the marker grid {grid}")
        if new_msgs[i]["content"] is msgs[i]["content"]:
            new_msgs[i]["content"] = list(msgs[i]["content"])
        new_msgs[i]["content"][j] = part
    return new_msgs, len(slots), n_pooled


def level_of(scale: int) -> str:
    for k, s in SCALE.items():
        if s == scale:
            return k
    raise ValueError(f"no pooling level with scale {scale}; known {SCALE}")


class _LRU:
    def __init__(self, n: int):
        self.n, self.d, self.lock = int(n), OrderedDict(), threading.Lock()
        self.on_evict = None   # called with the evicted value

    def get(self, key):
        with self.lock:
            if key in self.d:
                self.d.move_to_end(key)
                return self.d[key]
        return None

    def put(self, key, val):
        """Store `val` under `key` and return the stored value. A key already present keeps its OLD value (callers
        may still hold it; the new one is evicted instead) - two threads that missed the same key both end up with
        the same entry."""
        with self.lock:
            if key in self.d:
                self.d.move_to_end(key)
                if self.on_evict is not None and self.d[key] is not val:
                    self.on_evict(val)
                return self.d[key]
            self.d[key] = val
            while len(self.d) > self.n:
                _k, old = self.d.popitem(last=False)
                if self.on_evict is not None:
                    self.on_evict(old)
            return val


class PooledFeatureProvider:
    """Vision tower of `model_path` (local checkpoint dir or HF id); `part(image_path, scale)` -> image_embeds part."""

    def __init__(self, model_path: str, device: str = "cuda", vision: dict | None = None, cache_items: int = 512,
                 dtype: str = "bfloat16", scales=(2, 4), full_cache_items: int = 160):
        import torch
        self.model_path, self.device, self.dtype = str(model_path), device, getattr(torch, dtype)
        self.vision = {**VISION_DEFAULTS, **(vision or {})}
        self.scales = tuple(sorted({int(s) for s in scales}))   # every level is pooled from ONE encoder pass
        self.cache = _LRU(cache_items)
        # scale 1 = the unpooled image sent as embeds (vLLM refuses raw images next to image_embeds in one request,
        # so once a request holds a pooled item every image in it goes as features); ~40 MB a part -> own small LRU
        self.cache_full = _LRU(full_cache_items)
        # file-referenced parts (VAGENT_EMBEDS_DIR, transport.py): the file leaves with the cache entry, 10 min
        # later (a request that fetched the part just before may still be in flight; the longest forward is ~3 min)
        self.cache.on_evict = self.cache_full.on_evict = lambda item: drop_embeds_part(item[0], delay_s=EVICT_DELAY_S)
        self.lock = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}   # single-flight per image: one encode, not one per thread
        self.n_forward = 0
        self.forward_s = 0.0
        t0 = time.time()
        self.visual, self.processor = self._load(torch)
        self.load_s = time.time() - t0

    def _load(self, torch):
        from transformers import AutoConfig, AutoImageProcessor
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        cfg = AutoConfig.from_pretrained(self.model_path)
        visual = Qwen3VLVisionModel._from_config(cfg.vision_config, dtype=self.dtype)
        visual.load_state_dict(load_prefixed(self.model_path, "model.visual."), strict=True)
        visual = visual.to(self.device).eval()
        for p in visual.parameters():
            p.requires_grad_(False)
        ip = AutoImageProcessor.from_pretrained(self.model_path)
        ip.min_pixels, ip.max_pixels = self.vision["min_pixels"], self.vision["max_pixels"]
        if hasattr(ip, "size") and isinstance(ip.size, dict):
            ip.size = {**ip.size, "shortest_edge": self.vision["min_pixels"], "longest_edge": self.vision["max_pixels"]}
        return visual, ip

    def _encode(self, image_path: str):
        """One vision-tower pass: (base [n, d], deepstack [3 x [n, d]], native grid (1, h, w)); the caller pools."""
        import torch
        from PIL import Image
        t0 = time.time()
        with Image.open(image_path) as im:
            im = im.convert("RGB")
            enc = self.processor(images=[im], return_tensors="pt")
        pv, grid = enc["pixel_values"], enc["image_grid_thw"]
        with self.lock, torch.no_grad():
            out = self.visual(pv.to(self.device, self.visual.dtype), grid_thw=grid.to(self.device), return_dict=True)
            base, deeps = out.pooler_output, list(out.deepstack_features)
        self.n_forward += 1
        self.forward_s += time.time() - t0
        return base, deeps, tuple(int(x) for x in grid[0].tolist())

    def _pool(self, base, deeps, g, scale: int):
        import torch
        with torch.no_grad():
            pb, pd, pg = pool_image(base, deeps, g, level_of(scale), self.vision["merge_size"])
            return torch.cat([pb] + pd, dim=-1).cpu(), pg

    def features(self, image_path: str, scale: int):
        """(pooled [k, 4 x d] features on CPU, pooled grid) of `image_path` (scale 1 = unpooled)."""
        base, deeps, g = self._encode(image_path)
        return self._pool(base, deeps, g, scale)

    def part(self, image_path: str, scale: int) -> tuple[dict, tuple[int, int, int]]:
        """(image_embeds content part, grid) for `image_path` pooled by `scale` (cached, ready to send). A miss
        encodes the image ONCE and caches the parts of every configured scale (an item walks pool2 -> pool4 later;
        paper §3.2: encode once, pool later from the cached grid)."""
        src = str(Path(image_path).resolve())
        cache_of = lambda s: self.cache_full if s == 1 else self.cache   # noqa: E731
        hit = cache_of(int(scale)).get((src, int(scale)))
        if hit is not None:
            return hit
        with self.lock:
            klock = self._key_locks.setdefault(src, threading.Lock())
        with klock:   # a second thread that missed the same image waits here and then hits the cache
            hit = cache_of(int(scale)).get((src, int(scale)))
            if hit is not None:
                return hit
            base, deeps, g = self._encode(image_path)
            m = self.vision["merge_size"]
            res = None
            for s in sorted(set(self.scales) | {int(scale)}):
                if s != int(scale) and cache_of(s).get((src, s)) is not None:
                    continue   # already there (an earlier miss on another level wrote it)
                feats, pg = self._pool(base, deeps, g, s)
                if pg[1] * pg[2] // (m * m) < MIN_K and s != int(scale):
                    continue   # too small for this level; the policy never asks for it
                item = cache_of(s).put((src, s), (embeds_part(feats, pg), pg))
                if s == int(scale):
                    res = item
            return res

    def stats(self) -> dict:
        return {"model": self.model_path, "n_forward": self.n_forward, "forward_s": round(self.forward_s, 2),
                "cache_full_items": len(self.cache_full.d),
                "load_s": round(self.load_s, 1), "cached_parts": len(self.cache.d)}


class ZeroFeatureProvider:
    """Tests: zero features with the right grid, no model (the mock server counts the grid's tokens)."""

    def __init__(self, dim: int = 4 * 16, vision: dict | None = None, **_):
        self.dim, self.vision = int(dim), {**VISION_DEFAULTS, **(vision or {})}
        self.n_forward = 0

    def part(self, image_path: str, scale: int) -> tuple[dict, tuple[int, int, int]]:
        import torch
        from PIL import Image
        with Image.open(image_path) as im:
            w, h = im.size
        g = pooled_grid(w, h, scale, self.vision)
        if g is None:
            raise ValueError(f"{image_path}: too small for pooling x{scale}")
        k = g[1] * g[2] // (self.vision["merge_size"] ** 2)
        self.n_forward += 1
        return embeds_part(torch.zeros(k, self.dim, dtype=torch.bfloat16), g), g

    def stats(self) -> dict:
        return {"model": "zeros", "n_forward": self.n_forward}


def load_prefixed(model_path: str, prefix: str) -> dict:
    """Tensors of a safetensors checkpoint (local dir or cached HF id) whose names start with `prefix`, prefix stripped."""
    import json

    from safetensors.torch import load_file
    from transformers.utils.hub import cached_file
    out = {}
    index = cached_file(model_path, "model.safetensors.index.json", _raise_exceptions_for_missing_entries=False)
    if index:
        wm = json.load(open(index))["weight_map"]
        files = sorted({f for k, f in wm.items() if k.startswith(prefix)})
        root = Path(index).parent
        for f in files:
            sd = load_file(str(root / f))
            out.update({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)})
    else:
        single = cached_file(model_path, "model.safetensors")
        sd = load_file(single)
        out.update({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)})
    if not out:
        raise KeyError(f"{model_path}: no tensors with prefix {prefix!r}")
    return out


_PROVIDERS: dict = {}
_PLOCK = threading.Lock()


def get_provider(kind: str, model_path: str | None, device: str = "cuda", vision: dict | None = None,
                 cache_items: int = 512, dim: int = 64, scales=(2, 4), full_cache_items: int = 160):
    """Process-wide provider per (kind, model): the vision tower is loaded once for all episodes."""
    key = (kind, model_path or "", device)
    with _PLOCK:
        p = _PROVIDERS.get(key)
        if p is None:
            if kind == "zeros":
                p = ZeroFeatureProvider(dim=dim, vision=vision)
            elif kind == "hf":
                if not model_path:
                    raise ValueError("hist_pool.features: hf needs vision_model (the served checkpoint)")
                p = PooledFeatureProvider(model_path, device=device, vision=vision, cache_items=cache_items,
                                          scales=scales, full_cache_items=full_cache_items)
            else:
                raise ValueError(f"unknown feature provider {kind!r} (hf | zeros)")
            _PROVIDERS[key] = p
    return p
