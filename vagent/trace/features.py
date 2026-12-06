"""TRACE features for the online harness (2026-10-30): the served Qwen3-VL vision tower (as for hist_pool) plus the
decoder's input embedding table (for instruction relevance) and the layout client. One provider per process.

  order(src, instruction)        -> pi (full length N), cached per (image, instruction)
  trace_part(src, k, instruction) -> image_embeds part with the k kept rows (base + 3 DeepStack, raster order) on the
                                    compact rows x cols grid (vagent/trace/transport.py: vLLM derives M-RoPE positions
                                    from the grid, so rows sit on a compact grid, not at their original positions)
"""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

from vagent.trace.select import (alpha_star, current_keep, factor_k, greedy_order, history_keep, prior_field,
                                 relevance)
from vagent.trace.transport import embeds_part
from vagent.vision.features import PooledFeatureProvider, _LRU, load_prefixed


class TraceFeatureProvider(PooledFeatureProvider):
    def __init__(self, model_path: str, device: str = "cuda", vision: dict | None = None, layout: str = "omniparser",
                 alpha_cap: float = 2.0, zeta: float = 1.0, c_frac: float = 0.5, tau: float = 1.0,
                 rho_hist: float = 0.05, rho_cur: float = 0.2, enc_cache: int = 48, **kw):
        super().__init__(model_path, device=device, vision=vision, scales=(2,), **kw)
        import torch
        from transformers import AutoTokenizer

        from vagent.trace.layout import get_layout
        emb = load_prefixed(model_path, "model.language_model.embed_tokens.")["weight"]
        self.embed = emb.to(device=device, dtype=self.dtype)
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.layout = get_layout(layout)
        self.alpha_cap, self.zeta, self.c_frac, self.tau = alpha_cap, zeta, c_frac, tau
        self.rho_hist, self.rho_cur = rho_hist, rho_cur
        self.enc = _LRU(enc_cache)          # src -> (base, deeps, grid) on CPU
        self.orders = _LRU(4096)            # (src, instr) -> (pi, alpha, has_prior)
        self.parts = _LRU(1024)             # (src, k, instr) -> (part, grid)
        self.U = _LRU(256)
        self.select_s = 0.0
        self.n_select = 0
        self.n_prior = 0
        self._torch = torch

    def _encoded(self, src: str):
        hit = self.enc.get(src)
        if hit is None:
            base, deeps, g = self._encode(src)
            hit = (base.cpu(), [d.cpu() for d in deeps], g)
            self.enc.put(src, hit)
        return hit

    def _instr(self, text: str):
        torch = self._torch
        key = hashlib.sha1(text.encode()).hexdigest()
        hit = self.U.get(key)
        if hit is None:
            ids = self.tok(text, add_special_tokens=False).input_ids if text else []
            if ids:
                e = self.embed[torch.tensor(ids, device=self.embed.device)].float()
                e = e / e.norm(dim=1, keepdim=True).clamp_min(1e-12)
                mu = e.mean(0, keepdim=True)
                hit = torch.cat([mu / mu.norm().clamp_min(1e-12), e])
            else:
                hit = None
            self.U.put(key, (hit,))
            return hit
        return hit[0]

    def order(self, src: str, instruction: str):
        torch = self._torch
        src = str(Path(src).resolve())
        key = (src, hashlib.sha1(instruction.encode()).hexdigest())
        hit = self.orders.get(key)
        if hit is not None:
            return hit
        t0 = time.time()
        base, _deeps, g = self._encoded(src)
        m_ = self.vision["merge_size"]
        gh, gw = g[1] // m_, g[2] // m_
        with self.lock, torch.no_grad():
            z = base.to(self.device).float()
            z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)
            N = z.shape[0]
            a = relevance(z, self._instr(instruction), self.tau)
            w, h, boxes = self.layout.boxes(src)
            p = prior_field(boxes, w, h, gh, gw)
            if p is None:
                m, alpha = torch.ones(N, device=z.device), 0.0
            else:
                alpha = alpha_star(p, max(1, int(round(self.c_frac * N))), self.alpha_cap, self.zeta)
                m = (1.0 + alpha * N * p).to(z.device).float()
                self.n_prior += 1
            pi = greedy_order(z, a, m, N)
        res = (pi, alpha, p is not None)
        self.orders.put(key, res)
        self.select_s += time.time() - t0
        self.n_select += 1
        return res

    def n_tokens(self, src: str) -> int:
        return self._encoded(str(Path(src).resolve()))[0].shape[0]

    def trace_part(self, src: str, k: int, instruction: str, role: str = "hist"):
        """role hist: prefix + medoids (MKC); role cur: prefix + stride representatives (admission)."""
        torch = self._torch
        src = str(Path(src).resolve())
        key = (src, int(k), hashlib.sha1(instruction.encode()).hexdigest(), role)
        hit = self.parts.get(key)
        if hit is not None:
            return hit
        pi, _alpha, _hp = self.order(src, instruction)
        t0 = time.time()
        base, deeps, g = self._encoded(src)
        z = base.float()
        z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)
        rows, cols = factor_k(k)
        if rows * cols != int(k):
            raise ValueError(f"TRACE: k={k} is not a compact grid ({rows} x {cols})")
        keep = (history_keep(pi, z, k, self.rho_hist) if role == "hist"
                else current_keep(pi, z.shape[0], k, self.rho_cur))
        idx = torch.tensor(keep)
        feats = torch.cat([base[idx]] + [d[idx] for d in deeps], dim=-1)
        m_ = self.vision["merge_size"]
        grid = (1, m_ * rows, m_ * cols)
        item = (embeds_part(feats, grid), grid)
        self.parts.put(key, item)
        self.select_s += time.time() - t0
        return item

    def stats(self) -> dict:
        out = super().stats()
        out.update({"n_select": self.n_select, "select_s": round(self.select_s, 2), "n_prior": self.n_prior,
                    "layout": self.layout.stats()})
        return out


class TraceZeroProvider:
    """Tests: zero features, pi = raster order (no model, no detector)."""

    def __init__(self, dim: int = 64, vision: dict | None = None, **_):
        from vagent.vision.features import VISION_DEFAULTS
        self.dim, self.vision = int(dim), {**VISION_DEFAULTS, **(vision or {})}
        self.n_forward = 0
        self.select_s = 0.0

    def _grid(self, src):
        from PIL import Image

        from vagent.vision.features import merged_grid
        with Image.open(src) as im:
            return merged_grid(im.size[0], im.size[1], self.vision)

    def part(self, src: str, scale: int):
        import torch
        h2, w2 = self._grid(src)
        m = self.vision["merge_size"]
        g = (1, m * h2, m * w2)
        return embeds_part(torch.zeros(h2 * w2, self.dim, dtype=torch.bfloat16), g), g

    def trace_part(self, src: str, k: int, instruction: str, role: str = "hist"):
        import torch
        rows, cols = factor_k(k)
        m = self.vision["merge_size"]
        g = (1, m * rows, m * cols)
        self.n_forward += 1
        return embeds_part(torch.zeros(rows * cols, self.dim, dtype=torch.bfloat16), g), g

    def stats(self) -> dict:
        return {"model": "zeros", "n_forward": self.n_forward}


_PROVIDERS: dict = {}
_PLOCK = threading.Lock()


def get_trace_provider(kind: str, model_path: str | None, device: str = "cuda", vision: dict | None = None, **kw):
    key = (kind, model_path or "", device, tuple(sorted(kw.items())))
    with _PLOCK:
        p = _PROVIDERS.get(key)
        if p is None:
            if kind == "zeros":
                p = TraceZeroProvider(vision=vision)
            elif kind == "hf":
                if not model_path:
                    raise ValueError("hist_trace.features: hf needs vision_model (the served checkpoint)")
                p = TraceFeatureProvider(model_path, device=device, vision=vision, **kw)
            else:
                raise ValueError(f"unknown TRACE feature provider {kind!r} (hf | zeros)")
            _PROVIDERS[key] = p
    return p
