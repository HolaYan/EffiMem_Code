"""HistoryTextThumbPolicy (2026-10-15): training-free proxy for PVM.

Inherits hist_text unchanged; only ADDS `thumb_tokens`: an image that leaves the prompt and is replaced IN
PLACE by its verbatim screen text (old: xml_text) also keeps a tiny thumbnail of itself right after that text,
sized so the model sees about `thumb_tokens` visual tokens (Qwen: one token per 32 x 32 px after merging).
Question: does a small amount of in-place visual signal add anything over text alone for the frozen reader?
If not even this helps, a learned memory has to earn everything through training (PVM), and the cheap
proxy is ruled out as the method. With thumb_tokens = 0 the policy behaves exactly like hist_text.

2026-10-16 (G0 found thumbnails illegible: ~64 tokens is ~0.25x per side of the model input; "Reading, not
thinking", arXiv 2603.09095: VLMs keep accuracy at 0.5-1.0x resolution and drop sharply below). Two options,
both off by default, so earlier configs give the same prompts:

  crop_region   instead of a whole-screen thumbnail, keep in place the region acted on in that step (gold
                action bbox: in the teacher probe the history actions ARE the gold actions; a deployed agent
                has its own tap coordinates), enlarged x2, at least 448 px of the original (hist_evidence
                `crop_box`), shown at the model's normal input scale - legible, about 64 tokens for the
                448 px minimum. Steps without a region (typing, waiting, opening an app) keep text only.
  kept_scale    every history screenshot that is still KEPT as an image (not the current screen) is shown at
                kept_scale x the size the model would see for the original (as hist_images_v2), so 0.5 means
                about a quarter of the tokens. Which images are kept does not change: the budget is still
                counted on the originals, the question is only "same images, fewer pixels".
"""
from __future__ import annotations

import math
import threading
from pathlib import Path

from vagent.core.types import Segment
from vagent.memory.history_images import gold_pos_of
from vagent.memory.history_text import HistoryTextPolicy

TOKEN_PX = 32  # patch 16 x spatial merge 2


def thumb_size(w: int, h: int, tokens: int, token_px: int = TOKEN_PX) -> tuple[int, int]:
    """Size keeping the aspect ratio whose merged-token grid is about `tokens`."""
    s = math.sqrt(tokens * token_px * token_px / (w * h))
    return max(token_px, round(w * s)), max(token_px, round(h * s))


class HistoryTextThumbPolicy(HistoryTextPolicy):
    name = "hist_text_thumb"

    def __init__(self, env=None, thumb_tokens: int = 64, crop_region: bool = False, kept_scale: float = 1.0,
                 **cfg):
        super().__init__(env=env, **cfg)
        if thumb_tokens < 0:
            raise ValueError("hist_text_thumb.thumb_tokens must be >= 0")
        if (thumb_tokens or crop_region) and not self.xml:
            raise ValueError("hist_text_thumb.thumb_tokens / crop_region need old: *_text")
        if crop_region and self.text_source == "pdf":
            raise ValueError("hist_text_thumb.crop_region needs GUI action boxes (not available for documents)")
        if self.text_in_budget and (crop_region or kept_scale < 1):
            raise ValueError("hist_text_thumb.text_in_budget supports thumb_tokens only")
        if thumb_tokens and crop_region:
            raise ValueError("hist_text_thumb: thumb_tokens and crop_region are alternatives; set thumb_tokens: 0")
        if not 0 < kept_scale <= 1:
            raise ValueError("hist_text_thumb.kept_scale must be in (0, 1]")
        self.thumb_tokens, self.crop_region, self.kept_scale = int(thumb_tokens), bool(crop_region), float(kept_scale)
        self._scaled: dict[str, Segment] = {}     # kept original id -> its kept_scale copy
        self.n_no_region = 0
        self.kept_tokens_before = self.kept_tokens_after = 0
        self._thlock = threading.Lock()
        self._thumbs: dict[str, Segment] = {}     # text segment id -> thumbnail segment
        self._thumb_src: dict[str, str] = {}      # text segment id -> image path it replaces
        self.n_thumbs = 0

    def _thumb(self, src: Segment) -> Segment:
        from PIL import Image
        with Image.open(src.image_path) as im:
            w, h = im.size
            tw, th = thumb_size(w, h, self.thumb_tokens)
            out_dir = Path(getattr(self.env, "media_dir", Path(src.image_path).parent))
            dst = out_dir / f"thumb{self.thumb_tokens}_{src.id.replace('/', '_')}.png"
            im.convert("RGB").resize((tw, th), Image.LANCZOS).save(dst)
        seg = Segment(id=f"{src.id}@thumb{self.thumb_tokens}", kind=src.kind, step=src.step,
                      image_path=str(dst.resolve()), meta={"thumb_of": src.id, "size": [tw, th]})
        self.env.registry.register(seg)
        return seg

    def _model_input_size(self, w: int, h: int) -> tuple[int, int]:
        from vagent.core.vision import smart_resize
        v = self._vision
        rh, rw = smart_resize(h, w, v["patch_size"] * v["merge_size"], v["min_pixels"], v["max_pixels"])
        return rw, rh

    def _region(self, src: Segment) -> Segment | None:
        """The acted-on region of `src`, at the model's input scale; None if that step has no region."""
        from PIL import Image

        from vagent.memory.history_evidence import crop_box
        steps = getattr(self.env, "steps", None) or []
        pos = gold_pos_of(src.meta or {}, self._index_of())
        st = steps[pos] if pos is not None and 0 <= pos < len(steps) else {}
        b = ((st or {}).get("actionForm") or {}).get("bbox") or []
        if not (len(b) == 4 and b[2] > b[0] and b[3] > b[1]):
            return None
        with Image.open(src.image_path) as im:
            w, h = im.size
            box = crop_box(tuple(int(v) for v in b), (w, h))
            f = self._model_input_size(w, h)[0] / w
            cw, ch = box[2] - box[0], box[3] - box[1]
            out_dir = Path(getattr(self.env, "media_dir", Path(src.image_path).parent))
            dst = out_dir / f"region_{src.id.replace('/', '_')}_{'_'.join(map(str, box))}.png"
            im.convert("RGB").crop(box).resize((max(1, round(cw * f)), max(1, round(ch * f))), Image.LANCZOS).save(dst)
        seg = Segment(id=f"{src.id}@region", kind=src.kind, step=src.step, image_path=str(dst.resolve()),
                      meta={"thumb_of": src.id, "crop": list(box)})
        self.env.registry.register(seg)
        return seg

    def _kept_copy(self, src: Segment) -> Segment:
        with self._thlock:
            if src.id in self._scaled:
                return self._scaled[src.id]
        from PIL import Image
        with Image.open(src.image_path) as im:
            w, h = im.size
            mw, mh = self._model_input_size(w, h)
            tw, th = max(1, round(mw * self.kept_scale)), max(1, round(mh * self.kept_scale))
            out_dir = Path(getattr(self.env, "media_dir", Path(src.image_path).parent))
            dst = out_dir / f"kept_{src.id.replace('/', '_')}_x{self.kept_scale:g}.png"
            im.convert("RGB").resize((tw, th), Image.LANCZOS).save(dst)
        seg = Segment(id=f"{src.id}@kept{self.kept_scale:g}", kind=src.kind, step=src.step,
                      image_path=str(dst.resolve()), meta={"downscaled_from": src.id, "scale": self.kept_scale,
                                                           "scale_basis": "model_input", "size": [tw, th]})
        self.env.registry.register(seg)
        with self._thlock:
            self._scaled[src.id] = seg
            self.kept_tokens_before += self._img_tokens(src.image_path)
            self.kept_tokens_after += self._img_tokens(seg.image_path)
        return seg

    def _summary(self, seg: Segment) -> Segment | None:
        mem = super()._summary(seg)
        if mem is not None and (self.thumb_tokens or self.crop_region):
            with self._thlock:
                todo = mem.id not in self._thumbs
            if todo:
                extra = self._thumb(seg) if self.thumb_tokens else self._region(seg)
                with self._thlock:
                    if extra is None:
                        self.n_no_region += 1
                    self._thumbs[mem.id] = extra
                    self._thumb_src[mem.id] = seg.image_path
                    self.n_thumbs += extra is not None
        return mem

    def _ladder(self, path: str, by_path: dict) -> list[int]:
        """text_in_budget: text + thumbnail -> text -> dropped; the thumbnail is charged its real visual tokens."""
        lad = super()._ladder(path, by_path)
        if not lad or not self.thumb_tokens:
            return lad
        seg = by_path.get(path)
        mem = self._summaries.get(seg.id) if seg is not None else None
        th = self._thumbs.get(mem.id) if mem is not None else None
        return [lad[0] + self._img_tokens(th.image_path)] + lad if th is not None else lad

    def filter_view(self, view):
        out = super().filter_view(view)
        if self.thumb_tokens or self.crop_region:
            out = self._add_inplace(out)
        if self.kept_scale < 1:
            out = self._scale_kept(out)
        return out

    def _scale_kept(self, out):
        """Replace every kept history screenshot (all image-bearing events but the last) by its scaled copy."""
        from openhands.sdk import ImageContent

        from vagent.memory.history_images import _url_path
        events = list(out.events)
        img_events = [i for i, ev in enumerate(events)
                      if any(isinstance(c, ImageContent) for c in (self._content_of(ev)[0] or []))]
        if len(img_events) < 2:
            return out
        by_path = self._segments_by_path()
        changed = False
        for i in img_events[:-1]:
            content, kind = self._content_of(events[i])
            new = []
            for c in content:
                if isinstance(c, ImageContent):
                    urls = []
                    for u in c.image_urls:
                        sg = by_path.get(_url_path(u) or "")
                        if sg is None or (sg.meta or {}).keys() & {"thumb_of", "downscaled_from", "recalled_from"}:
                            urls.append(u)
                        else:
                            urls.append(Path(self._kept_copy(sg).image_path).as_uri())
                            changed = True
                    c = c.model_copy(update={"image_urls": urls})
                new.append(c)
            events[i] = self._with_content(events[i], kind, new)
        if not changed:
            return out
        return self._finish(out.model_copy(update={"events": events}), events)

    def _add_inplace(self, out):
        from openhands.sdk import ImageContent, TextContent
        with self._thlock:
            by_text = {}
            for mid, th in self._thumbs.items():
                s = self.env.registry.by_id.get(mid)
                if self.text_in_budget and self._level.get(self._thumb_src.get(mid, ""), 0) > 0:
                    continue   # downgraded to text only
                if s is not None and th is not None:
                    by_text[s.text] = th
        if not by_text:
            return out
        events, changed = list(out.events), False
        for i, ev in enumerate(events):
            content, kind = self._content_of(ev)
            if not content:
                continue
            new = []
            for c in content:
                new.append(c)
                if isinstance(c, TextContent) and c.text in by_text:   # the screen text, in place
                    new.append(ImageContent(image_urls=[Path(by_text[c.text].image_path).as_uri()]))
                    changed = True
            if len(new) != len(content):
                events[i] = self._with_content(ev, kind, new)
        if not changed:
            return out
        return self._finish(out.model_copy(update={"events": events}), events)

    def store_state(self):
        out = super().store_state() or {}
        out["n_thumbs"] = self.n_thumbs
        if self.crop_region:
            out["n_no_region"] = self.n_no_region
        if self.kept_scale < 1:
            out.update({"n_kept_scaled": len(self._scaled), "kept_tokens_before": self.kept_tokens_before,
                        "kept_tokens_after": self.kept_tokens_after})
        return out or None
