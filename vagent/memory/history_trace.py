"""HistoryTracePolicy (2026-10-30): TRACE (arXiv:2609.10297) reproduced as a baseline on Qwen3-VL (the authors'
code is not released), following the paper's multi-step setting.

Every frame keeps a subset of its OWN native visual tokens, ordered by TRACE's pi (instruction relevance x OmniParser
layout prior x novelty, greedy matching pursuit; vagent/trace/select.py):
  admission (current frame)  k_c = c N tokens: prefix pi[:k_c - g_c] + g_c stride representatives, g_c = ceil(rho_cur k_c)
  history (MKC)              k_h = h N tokens: prefix pi[:k_h - g_h] + g_h medoids,              g_h = ceil(rho_hist k_h)
Defaults = the paper's mild multi-step budget (c, h) = (50%, 10%) and its lightest repair doses (rho_cur 0.2,
rho_hist 0.05; "most multi-step benchmarks use a light dose"). No shared token budget: TRACE has none.
The one deviation: kept rows are sent on a compact rows x cols grid in raster order of their original positions
(vLLM derives M-RoPE positions from the image grid); the paper keeps original positions.

In the harness prompt a cropped frame is a MARKER PNG of exactly k tokens (vagent/trace/transport.py); at egress
(`transform_request`) markers become `image_embeds` with the kept rows; any image left whole in that request is sent
as its full features (vLLM takes no raw image next to image_embeds), as in hist_pool.

  c, h          kept fractions of the current / history frames (0.5, 0.1)
  rho_cur, rho_hist  repair doses (0.2, 0.05)
  alpha_cap     prior strength cap (paper's fixed-config value 2); zeta 1; c_frac = c (the k of Eq. 9 is k_c)
  vision_model  the served checkpoint (vision tower + input embeddings); features hf | zeros; layout omniparser | stub
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from vagent.core.types import Segment
from vagent.memory.history_images import HistoryImagesPolicy, _url_path
from vagent.trace.select import factor_k
from vagent.trace.transport import MIN_K, TOKEN_PX


class HistoryTracePolicy(HistoryImagesPolicy):
    name = "hist_trace"

    def __init__(self, env=None, c: float = 0.5, h: float = 0.1, rho_cur: float = 0.2, rho_hist: float = 0.05,
                 alpha_cap: float = 2.0, zeta: float = 1.0, tau: float = 1.0, vision_model: str | None = None,
                 features: str = "hf", layout: str = "omniparser", trace_device: str = "cuda", **cfg):
        for k in ("keep_last", "old", "select", "rewrite", "links", "recall", "fill", "text_in_budget", "budget"):
            if k in cfg:
                raise ValueError(f"hist_trace does not take {k}")
        super().__init__(env=env, **cfg)
        if not (0 < h <= c <= 1):
            raise ValueError("hist_trace needs 0 < h <= c <= 1")
        self.c, self.h = float(c), float(h)
        self.trace_cfg = {"rho_hist": float(rho_hist), "rho_cur": float(rho_cur), "alpha_cap": float(alpha_cap),
                          "zeta": float(zeta), "c_frac": float(c), "tau": float(tau), "layout": layout}
        self.vision_model, self.features, self.trace_device = vision_model, features, trace_device
        self._tlock2 = threading.Lock()
        self._markers: dict[tuple[str, int], Segment] = {}
        self._marker_info: dict[str, tuple[str, int]] = {}
        self.n_crop_calls = 0           # prompts with at least one cropped frame
        self.n_markers_sent = self.n_full_sent = self.n_transformed_calls = 0
        self.transform_s = 0.0

    # ---- markers -----------------------------------------------------------------------------------
    def _n_tokens(self, path: str) -> int:
        from PIL import Image

        from vagent.vision.features import merged_grid
        with Image.open(path) as im:
            h2, w2 = merged_grid(im.size[0], im.size[1], self._vision)
        return h2 * w2

    def _k(self, path: str, frac: float) -> int:
        n = self._n_tokens(path)
        r, c = factor_k(max(MIN_K, int(round(frac * n))))
        return min(n, r * c)

    def _marker(self, seg: Segment, k: int, role: str) -> Segment:
        key = (seg.image_path, int(k), role)
        with self._tlock2:
            if key in self._markers:
                return self._markers[key]
        from PIL import Image
        rows, cols = factor_k(k)
        out_dir = Path(getattr(self.env, "media_dir", Path(seg.image_path).parent))
        dst = out_dir / f"trace{role}{k}_{seg.id.replace('/', '_')}.png"
        with Image.open(seg.image_path) as im:
            im.convert("RGB").resize((cols * TOKEN_PX, rows * TOKEN_PX), Image.LANCZOS).save(dst)
        mk = Segment(id=f"{seg.id}@trace{role}{k}", kind=seg.kind, step=seg.step, image_path=str(dst.resolve()),
                     meta={"trace_from": seg.id, "k": int(k), "role": role, "grid": [1, 2 * rows, 2 * cols]})
        self.env.registry.register(mk)
        with self._tlock2:
            self._markers[key] = mk
            self._marker_info[mk.image_path] = (seg.image_path, int(k), role)
        return mk

    # ---- the decision: admission crop (current) and MKC crop (history) --------------------------------------
    def filter_view(self, view):
        from openhands.sdk import ImageContent
        t0 = time.perf_counter()
        events = list(view.events)
        with self._lock:
            self._summaries_in_prompt = set()
        groups = []
        for i, ev in enumerate(events):
            content, _ = self._content_of(ev)
            if not content:
                continue
            imgs = [(ci, ui, u) for ci, c in enumerate(content) if isinstance(c, ImageContent)
                    for ui, u in enumerate(c.image_urls)]
            if imgs:
                groups.append((i, imgs))
        if not groups:
            return self._finish(view, events)
        by_path = self._segments_by_path()
        swap, newly = {}, []
        for gi, (ei, imgs) in enumerate(groups):
            role, frac = ("cur", self.c) if gi == len(groups) - 1 else ("hist", self.h)
            for ci, ui, u in imgs:
                seg = by_path.get(_url_path(u))
                if seg is None or not seg.image_path:
                    continue
                k = self._k(seg.image_path, frac)
                if k >= self._n_tokens(seg.image_path):
                    continue
                mk = self._marker(seg, k, role)
                swap[(ei, ci, ui)] = Path(mk.image_path).as_uri()
                if role == "hist" and seg.id not in self._omitted_k:
                    self._omitted_k.add(seg.id)
                    newly.append((seg.id, mk.id, k))
        if not swap:
            return self._finish(view, events)
        new_events = list(events)
        for ei in sorted({key[0] for key in swap}):
            content, kind = self._content_of(events[ei])
            out = []
            for ci, c in enumerate(content):
                if isinstance(c, ImageContent):
                    urls = [swap.get((ei, ci, ui), u) for ui, u in enumerate(c.image_urls)]
                    out.append(c.model_copy(update={"image_urls": urls}))
                else:
                    out.append(c)
            new_events[ei] = self._with_content(events[ei], kind, out)
        for sid, mid, k in newly:
            self.record_op("compress", [sid], new_ids=[mid], reason=f"TRACE MKC crop to k_h={k}")
        self.n_crop_calls += 1
        self.alloc_s += time.perf_counter() - t0
        self.n_alloc += 1
        return self._finish(view.model_copy(update={"events": new_events}), new_events)

    @property
    def _omitted_k(self) -> set:
        if not hasattr(self, "_omk"):
            self._omk = set()
        return self._omk

    # ---- egress: markers -> image_embeds -------------------------------------------------------------
    def _provider(self):
        from vagent.trace.features import get_trace_provider
        return get_trace_provider(self.features, self.vision_model, device=self.trace_device, vision=self._vision,
                                  **self.trace_cfg)

    def transform_request(self, req: dict) -> tuple[dict, int]:
        msgs = req.get("messages") or []
        if not self._marker_info:
            return req, 0
        t0 = time.time()
        slots = []
        for i, m in enumerate(msgs):
            c = m.get("content")
            if not isinstance(c, list):
                continue
            for j, p in enumerate(c):
                if not (isinstance(p, dict) and p.get("type") == "image_url"):
                    continue
                path = _url_path(p["image_url"]["url"])
                if not path:
                    raise ValueError(f"hist_trace: image part is not a file:// URL ({str(p['image_url']['url'])[:60]})")
                with self._tlock2:
                    info = self._marker_info.get(path)
                slots.append((i, j, path, info))
        n_mk = sum(1 for s in slots if s[3] is not None)
        if not n_mk:
            return req, 0
        prov, instr = self._provider(), self._task_text()
        new_msgs = [dict(m) for m in msgs]
        for i, j, path, info in slots:
            if info is not None:
                part, _g = prov.trace_part(info[0], info[1], instr, info[2])
            else:
                part, _g = prov.part(path, 1)
            if new_msgs[i]["content"] is msgs[i]["content"]:
                new_msgs[i]["content"] = list(msgs[i]["content"])
            new_msgs[i]["content"][j] = part
        with self._tlock2:
            self.n_markers_sent += n_mk
            self.n_full_sent += len(slots) - n_mk
            self.n_transformed_calls += 1
            self.transform_s += time.time() - t0
        return {**req, "messages": new_msgs}, len(slots)

    def store_state(self):
        out = super().store_state() or {}
        out.update({"trace_c": self.c, "trace_h": self.h, **{f"trace_{k}": v for k, v in self.trace_cfg.items()},
                    "n_crop_calls": self.n_crop_calls, "n_markers": len(self._markers),
                    "n_markers_sent": self.n_markers_sent, "n_full_sent": self.n_full_sent,
                    "n_transformed_calls": self.n_transformed_calls, "transform_s": round(self.transform_s, 2),
                    "alloc_s": self.alloc_s, "n_alloc": self.n_alloc})
        if self._marker_info:
            try:
                out["features"] = self._provider().stats()
            except Exception as e:
                out["features"] = {"error": repr(e)[:200]}
        return out
