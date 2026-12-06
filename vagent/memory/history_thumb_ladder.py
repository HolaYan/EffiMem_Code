"""HistoryThumbLadderPolicy (2026-10-28, v10): the matched-budget THUMBNAIL comparator of the paper.

Same allocator as the text ladder (hist_text with text_in_budget: budget, select, rewrite: batched, low_water,
nonzero placeholder cost), but the middle rung is a small thumbnail of the screen instead of its verbatim text:
    image  ->  thumbnail (~thumb_tokens visual tokens, charged to the same budget)  ->  placeholder
So FIFO + thumbnails (select: recent) and "value order + thumbnails" (select: value) can be compared with the
text ladder at the same budget: only the kind of the middle rung differs. No text source is read, no model call.
Config: policy: hist_thumb_ladder, policy_cfg: {budget: 8000, select: recent|value, rewrite: batched,
                                                low_water: 0.5, thumb_tokens: 64}
(text_in_budget is implied; keep_last / links / convert / min_text_chars are not supported.)
"""
from __future__ import annotations

import threading
from pathlib import Path

from vagent.core.types import Kind, Segment
from vagent.memory.history_text import HistoryTextPolicy
from vagent.memory.history_text_thumb import thumb_size


class HistoryThumbLadderPolicy(HistoryTextPolicy):
    name = "hist_thumb_ladder"

    def __init__(self, env=None, thumb_tokens: int = 64, **cfg):
        for k in ("old", "text_source", "convert", "min_text_chars", "keep_cropped", "progress_note", "full_text"):
            if k in cfg:
                raise ValueError(f"hist_thumb_ladder does not take {k} (its middle rung is a thumbnail, not text)")
        if int(thumb_tokens) < 1:
            raise ValueError("hist_thumb_ladder.thumb_tokens must be >= 1")
        cfg.setdefault("rewrite", "batched")
        super().__init__(env=env, old="xml_text", text_in_budget=True, **cfg)
        self.thumb_tokens = int(thumb_tokens)
        self._thl = threading.Lock()
        self.n_thumbs = 0
        self.thumb_tokens_total = 0   # visual tokens of the thumbnails made (as the model sees them)
        self.implicit_evict_reason = self.implicit_evict_reason.replace("xml_text", f"thumb{self.thumb_tokens}")

    # ---- the middle rung: a thumbnail segment instead of a text segment ----------------------------
    def _summary(self, seg: Segment) -> Segment | None:
        with self._tlock:
            if seg.id in self._summaries:
                return self._summaries[seg.id]
        from PIL import Image
        v = self._vision
        token_px = int(v.get("patch_size", 16)) * int(v.get("merge_size", 2))
        with Image.open(seg.image_path) as im:
            w, h = im.size
            tw, th = thumb_size(w, h, self.thumb_tokens, token_px=token_px)
            out_dir = Path(getattr(self.env, "media_dir", Path(seg.image_path).parent))
            dst = out_dir / f"thumb{self.thumb_tokens}_{seg.id.replace('/', '_')}.png"
            if not dst.exists():
                im.convert("RGB").resize((tw, th), Image.LANCZOS).save(dst)
        mem = Segment(id=f"{seg.id}@thumb{self.thumb_tokens}", kind=Kind.OBS_IMAGE, step=seg.step,
                      image_path=str(dst.resolve()), meta={"thumb_of": seg.id, "size": [tw, th],
                                                           "gold_pos": (seg.meta or {}).get("gold_pos")})
        self.env.registry.register(mem)
        with self._tlock:
            self._summaries[seg.id] = mem
            self.n_thumbs += 1
            self.thumb_tokens_total += self._img_tokens(mem.image_path)
        self.record_op("compress", [seg.id], new_ids=[mem.id], reason=f"thumbnail ~{self.thumb_tokens} visual tokens")
        return mem

    def _text_tokens(self, path: str, by_path: dict) -> int:
        """The rung's cost: the thumbnail's visual tokens (not text tokens)."""
        if path not in self._ttok_cache:
            seg = by_path.get(path)
            mem = self._summary(seg) if seg is not None else None
            self._ttok_cache[path] = self._img_tokens(mem.image_path) if mem is not None else 0
        return self._ttok_cache[path]

    def _coverage(self, seg: Segment) -> dict:   # no XML is read for this policy
        return {"coverage": 0.0, "has_text": False, "has_xml": False}

    def store_state(self):
        out = super().store_state() or {}
        for k in ("text_source", "n_xml_text", "xml_text_chars", "n_xml_missing", "n_forced_text", "coverage_mean"):
            out.pop(k, None)
        out.update({"n_thumbs": self.n_thumbs, "thumb_tokens_total": self.thumb_tokens_total,
                    "thumb_tokens": self.thumb_tokens})
        return out
