"""HistoryPoolPolicy (v9, 2026-10-27): pooled visual features as history levels, online.

Inherits hist_text (text_in_budget, rewrite: batched, old: *_text) unchanged and ADDS the two pooled levels of the
training bank in front of the text ladder, so an evicted history image now walks
    image -> pooled x1/4 (+ its text) -> pooled x1/16 (+ its text) -> text -> [short text] -> placeholder
exactly as the offline allocator of vagent/vision/states.py (allocator_v1) does for training condition C. Screens
without text keep the pooled levels only (as in training) and then drop to the placeholder.

In the prompt the harness builds, a pooled image is a MARKER PNG in the image's own slot: the original resized to
the pooled grid (32 px per pooled token), so the ledger, the policy's budget and the recorder count it as exactly
the pooled tokens (vagent/trace/transport.py). Right before the request leaves the egress proxy (`transform_request`,
EpisodeCtx.request_transform), every marker is replaced by an `image_embeds` part holding the pooled features of
the original image from the SERVED checkpoint's vision tower (vagent/vision/features.py; vLLM --enable-mm-embeds).
The text note follows the marker, as in training (image + note).

  pool_levels     scales of the pooled levels, richest first (default [2, 4] = tokens / 4, tokens / 16)
  vision_model    checkpoint whose vision tower encodes the images (the served model: merged LoRA, or the original)
  features        hf (default) | zeros (tests: zero features of the right shape)
  pool_device     where the vision tower runs (default cuda: the server's GPU; ~1.3 GB)
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from vagent.core.types import Kind, Segment
from vagent.memory.history_text import HistoryTextPolicy
from vagent.vision.features import embed_messages, get_provider, pooled_marker

HDR_NOTE = "[earlier screen (step {step})]"
HDR_PDF = "[earlier image of {where} (step {step})]"


class HistoryPoolPolicy(HistoryTextPolicy):
    name = "hist_pool"

    def __init__(self, env=None, pool_levels=(2, 4), vision_model: str | None = None, features: str = "hf",
                 pool_device: str = "cuda", pool_cache: int = 512, pool_full_cache: int = 160, feature_dim: int = 64,
                 **cfg):
        super().__init__(env=env, **cfg)
        if not (self.text_in_budget and self.rewrite == "batched" and self.xml):
            raise ValueError("hist_pool needs text_in_budget: true, rewrite: batched and old: *_text")
        levels = [int(s) for s in pool_levels]
        if not levels or any(s < 2 for s in levels) or levels != sorted(levels):
            raise ValueError(f"hist_pool.pool_levels must be increasing scales >= 2, got {pool_levels}")
        self.pool_levels, self.vision_model, self.features = levels, vision_model, features
        self.pool_device, self.pool_cache, self.feature_dim = pool_device, int(pool_cache), int(feature_dim)
        self.pool_full_cache = int(pool_full_cache)
        self._plock = threading.Lock()
        self._markers: dict[tuple[str, int], Segment | None] = {}   # (image path, scale) -> marker segment
        self._marker_info: dict[str, tuple[str, int, tuple]] = {}   # marker path -> (image path, scale, grid)
        self._headers: set[str] = set()                               # image ids whose "text" is a header only
        self.n_embeds_sent = 0          # marker parts replaced by pooled features
        self.n_full_embeds_sent = 0     # unpooled images sent as features (the current screen, full-level history)
        self.n_transformed_calls = 0
        self.transform_s = 0.0          # time spent building the egress request (features + base64)

    # ---- levels ------------------------------------------------------------------------------------
    def _marker(self, seg: Segment, scale: int) -> Segment | None:
        key = (seg.image_path, scale)
        with self._plock:
            if key in self._markers:
                return self._markers[key]
        out_dir = Path(getattr(self.env, "media_dir", Path(seg.image_path).parent))
        dst = out_dir / f"pool{scale}_{seg.id.replace('/', '_')}.png"
        g = pooled_marker(seg.image_path, scale, self._vision, dst)
        mk = None
        if g is not None:
            mk = Segment(id=f"{seg.id}@pool{scale}", kind=seg.kind, step=seg.step, image_path=str(dst.resolve()),
                         meta={"pooled_from": seg.id, "scale": scale, "grid": list(g)})
            self.env.registry.register(mk)
        with self._plock:
            self._markers[key] = mk
            if mk is not None:
                self._marker_info[mk.image_path] = (seg.image_path, scale, g)
        return mk

    def _summary(self, seg: Segment) -> Segment | None:
        """No text for this image: a header-only note stands for it, so the pooled levels can still be used
        (the header itself is not shown; see _add_markers)."""
        mem = super()._summary(seg)
        if mem is not None:
            return mem
        with self._tlock:
            if seg.id in self._summaries:
                return self._summaries[seg.id]
        m = seg.meta or {}
        if self.text_source == "pdf" and m.get("page") is not None:
            where = f"{m['doc_id']} page {m['page']}" + (" (crop)" if m.get("crop") is not None else "")
            text = HDR_PDF.format(where=where, step=seg.step)
        else:
            text = HDR_NOTE.format(step=seg.step)
        hdr = Segment(id=f"{seg.id}@hdr", kind=Kind.OBS_TEXT, step=seg.step, text=text,
                      meta={"header_of": seg.id, **({"page": m["page"]} if "page" in m else {})})
        self.env.registry.register(hdr)
        with self._tlock:
            self._summaries[seg.id] = hdr
            self._headers.add(seg.id)
        return hdr

    def _n_pools(self, path: str, by_path: dict) -> int:
        seg = by_path.get(path)
        if seg is None:
            return 0
        return sum(1 for s in self.pool_levels if self._marker(seg, s) is not None)

    def _ladder(self, path: str, by_path: dict) -> list[int]:
        """pooled x1/4 (+text) -> pooled x1/16 (+text) -> text -> [short]; no text: the pooled levels only."""
        base = super()._ladder(path, by_path)
        seg = by_path.get(path)
        if seg is None:
            return base
        hdr = seg.id in self._headers
        tc = 0 if hdr else (base[0] if base else 0)
        pools = []
        for s in self.pool_levels:
            mk = self._marker(seg, s)
            if mk is not None:
                pools.append(self._img_tokens(mk.image_path) + tc)
        return pools + ([] if hdr else base)

    def _pooled_now(self) -> dict[str, tuple[Segment, Segment, bool]]:
        """text shown -> (marker, image segment, header only) for every image held at a pooled level."""
        by_path = self._segments_by_path()
        out = {}
        with self._lock:
            items = [(p, lv) for p, lv in self._level.items() if p in self._as_text]
        for p, lv in items:
            seg = by_path.get(p)
            if seg is None:
                continue
            pools = [s for s in self.pool_levels if self._marker(seg, s) is not None]
            if lv < len(pools):
                mem = self._summaries.get(seg.id)
                if mem is not None:
                    out[mem.text] = (self._markers[(p, pools[lv])], seg, seg.id in self._headers)
        return out

    # ---- rendering -----------------------------------------------------------------------------
    def filter_view(self, view):
        out = super().filter_view(view)
        return self._add_markers(out)

    def _add_markers(self, out):
        from openhands.sdk import ImageContent, TextContent
        pooled = self._pooled_now()
        if not pooled:
            return out
        events, changed, hidden = list(out.events), False, set()
        for i, ev in enumerate(events):
            content, kind = self._content_of(ev)
            if not content:
                continue
            new = []
            for c in content:
                hit = pooled.get(c.text) if isinstance(c, TextContent) else None
                if hit is None:
                    new.append(c)
                    continue
                mk, seg, header = hit
                new.append(ImageContent(image_urls=[Path(mk.image_path).as_uri()]))   # the image's own slot
                if header:
                    hidden.add(self._summaries[seg.id].id)
                else:
                    new.append(c)
                changed = True
            if changed:
                events[i] = self._with_content(ev, kind, new)
        if not changed:
            return out
        if hidden:
            with self._lock:
                self._summaries_in_prompt -= hidden
        return self._finish(out.model_copy(update={"events": events}), events)

    # ---- egress: markers -> image_embeds ----------------------------------------------------------
    def _provider(self):
        return get_provider(self.features, self.vision_model, device=self.pool_device, vision=self._vision,
                            cache_items=self.pool_cache, dim=self.feature_dim, scales=tuple(self.pool_levels),
                            full_cache_items=self.pool_full_cache)

    def transform_request(self, req: dict) -> tuple[dict, int]:
        """Egress: marker images -> pooled `image_embeds`. vLLM (chat_utils._resolve_items) refuses raw images and
        image_embeds in ONE request, so when a request holds at least one pooled item every other image in it (the
        current screen, full-level history, crops) is sent as its unpooled features too (scale 1, same vision tower;
        encoded once, the pooled levels are cached from that pass). A request without pooled items is left as is."""
        msgs = req.get("messages") or []
        if not self._marker_info:
            return req, 0
        t0 = time.time()
        with self._plock:
            info = dict(self._marker_info)
        new_msgs, n_slots, n_pooled = embed_messages(msgs, info, self._provider(), who="hist_pool")
        if not n_pooled:
            return req, 0
        with self._plock:
            self.n_embeds_sent += n_pooled
            self.n_full_embeds_sent += n_slots - n_pooled
            self.n_transformed_calls += 1
            self.transform_s += time.time() - t0
        return {**req, "messages": new_msgs}, n_slots

    def store_state(self):
        out = super().store_state() or {}
        by_path = self._segments_by_path()
        with self._lock:
            lv = {p: l for p, l in self._level.items() if p in self._as_text}
        n_at = {f"pool{s}": 0 for s in self.pool_levels}
        for p, l in lv.items():
            seg = by_path.get(p)
            pools = [s for s in self.pool_levels if seg is not None and self._markers.get((p, s)) is not None]
            if l < len(pools):
                n_at[f"pool{pools[l]}"] += 1
        out.update({"pool_levels": self.pool_levels, "n_at_pool": n_at,
                    "n_markers": sum(1 for v in self._markers.values() if v is not None),
                    "n_headers": len(self._headers), "n_embeds_sent": self.n_embeds_sent,
                    "n_full_embeds_sent": self.n_full_embeds_sent, "n_transformed_calls": self.n_transformed_calls,
                    "transform_s": round(self.transform_s, 2)})
        if self._marker_info:
            try:
                out["features"] = self._provider().stats()
            except Exception as e:  # provider not loadable here (e.g. no GPU): report, do not fail the run
                out["features"] = {"error": repr(e)[:200]}
        return out
