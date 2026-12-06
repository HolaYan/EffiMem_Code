"""HistoryImagesPolicyV2 (2026-10-11): `old: downscale` relative to what the model actually sees.

Why a new policy: HistoryImagesPolicy._downscaled
scales the ORIGINAL file by `scale` per side. The server's processor then applies Qwen's smart_resize with
`max_pixels` (serve config: 1003520, i.e. at most ~968 visual tokens per image). AndroTMem screenshots are
~3.0 Mpx, so a 0.75x copy (~1.7 Mpx) is still above the cap and is resized back to the same size as the
original: the VERA-style run (`diag_androtmem_vera_vera_20261009-024659_4bf12a08de`) sent 35% fewer pixels
but the same number of history-image tokens as NoOp (17,146 vs 17,109 per call).

This policy computes the size the model would see for the original (smart_resize with the same
min/max_pixels, from `vision`, defaults = serve config) and scales THAT by `scale`, so `scale: 0.75` really
means 0.75x per side of the model input (~56% of the tokens). Everything else is inherited unchanged from
HistoryImagesPolicy; the original policy (`hist_images`) and its runs are left as they were, for comparison.

It also records, per downscaled image, the token count before / after (`store_state`), so a run can be
checked for "downscale actually saved tokens" before its scores are read.
"""
from __future__ import annotations

from pathlib import Path

from vagent.core.types import Segment
from vagent.memory.history_images import HistoryImagesPolicy


class HistoryImagesPolicyV2(HistoryImagesPolicy):
    name = "hist_images_v2"

    def __init__(self, env=None, **cfg):
        super().__init__(env=env, **cfg)
        self.n_downscaled = 0             # downscaled copies made
        self.n_downscale_no_saving = 0    # copies whose visual tokens are not below the original's
        self.downscale_tokens_before = 0  # sum of the originals' visual tokens (as the model sees them)
        self.downscale_tokens_after = 0   # sum of the copies' visual tokens

    def _model_input_size(self, w: int, h: int) -> tuple[int, int]:
        """(width, height) the server's processor would turn this image into (Qwen smart_resize)."""
        from vagent.core.vision import smart_resize
        v = self._vision
        rh, rw = smart_resize(h, w, v["patch_size"] * v["merge_size"], v["min_pixels"], v["max_pixels"])
        return rw, rh

    def _downscaled(self, seg: Segment) -> Segment:
        if seg.id not in self._small:
            from PIL import Image
            src = Path(seg.image_path)
            out_dir = Path(getattr(self.env, "media_dir", src.parent))
            dst = out_dir / f"hist_{seg.id.replace('/', '_')}_v2x{self.scale:g}.png"
            with Image.open(src) as im:
                w, h = im.size
                mw, mh = self._model_input_size(w, h)
                tw, th = max(1, round(mw * self.scale)), max(1, round(mh * self.scale))
                im.convert("RGB").resize((tw, th), Image.LANCZOS).save(dst)
            small = Segment(id=f"{seg.id}@v2x{self.scale:g}", kind=seg.kind, step=seg.step,
                            image_path=str(dst.resolve()),
                            meta={"downscaled_from": seg.id, "scale": self.scale, "scale_basis": "model_input",
                                  "model_input_size": [mw, mh], "size": [tw, th]})
            self.env.registry.register(small)
            self._small[seg.id] = small
            before, after = self._img_tokens(str(src)), self._img_tokens(str(dst))
            self.n_downscaled += 1
            self.downscale_tokens_before += before
            self.downscale_tokens_after += after
            if after >= before:
                self.n_downscale_no_saving += 1
        return self._small[seg.id]

    def store_state(self):
        out = super().store_state() or {}
        if self.old == "downscale":
            out.update({"n_downscaled": self.n_downscaled,
                        "n_downscale_no_saving": self.n_downscale_no_saving,
                        "downscale_tokens_before": self.downscale_tokens_before,
                        "downscale_tokens_after": self.downscale_tokens_after})
        return out or None
