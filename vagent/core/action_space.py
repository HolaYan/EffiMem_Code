"""Coordinate-system mapping for GUI actions (docs/agent-runtime-architecture.md §5.3).

- rel1000:     model outputs 0..1000 relative coords (Qwen3-VL family; also AndroTMem's prompt).
- abs_resized: model outputs absolute pixels on the *smart-resized* image (Qwen2.5-VL family).
Both map back to the device's original resolution.
"""
from __future__ import annotations

from dataclasses import dataclass

from vagent.core.vision import smart_resize


@dataclass
class CoordinateMapper:
    system: str = "rel1000"          # rel1000 | abs_resized
    scale: int = 1000                # for rel systems
    factor: int = 28                 # abs_resized: patch*merge of the model (28 for Qwen2.5-VL)
    min_pixels: int = 4 * 28 * 28
    max_pixels: int = 12845056

    def to_pixel(self, x: float, y: float, orig_w: int, orig_h: int) -> tuple[int, int]:
        if self.system == "rel1000":
            # identical to AndroTMem's denormalize_prediction: round(v/scale * (W-1)), clamped
            px = round(float(x) / self.scale * (orig_w - 1))
            py = round(float(y) / self.scale * (orig_h - 1))
        elif self.system == "abs_resized":
            rh, rw = smart_resize(orig_h, orig_w, self.factor, self.min_pixels, self.max_pixels)
            px = round(float(x) * orig_w / rw)
            py = round(float(y) * orig_h / rh)
        else:
            raise ValueError(f"unknown coordinate system {self.system}")
        return max(0, min(int(px), orig_w - 1)), max(0, min(int(py), orig_h - 1))

    def from_pixel(self, px: float, py: float, orig_w: int, orig_h: int) -> tuple[float, float]:
        if self.system == "rel1000":
            return px / max(orig_w - 1, 1) * self.scale, py / max(orig_h - 1, 1) * self.scale
        rh, rw = smart_resize(orig_h, orig_w, self.factor, self.min_pixels, self.max_pixels)
        return px * rw / orig_w, py * rh / orig_h

    @classmethod
    def from_serve_cfg(cls, serve_cfg: dict) -> "CoordinateMapper":
        vis = serve_cfg.get("vision") or {}
        mm = serve_cfg.get("mm_processor_kwargs") or {}
        kw = {"system": serve_cfg.get("coord_system", "rel1000"),
              "factor": vis.get("patch_size", 14) * vis.get("merge_size", 2)}
        if mm.get("min_pixels"):
            kw["min_pixels"] = mm["min_pixels"]
        if mm.get("max_pixels"):
            kw["max_pixels"] = mm["max_pixels"]
        return cls(**kw)
