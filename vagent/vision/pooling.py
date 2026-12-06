"""Fixed spatial pooling of Qwen3-VL visual features (v9, 2026-10-27).

Qwen3-VL hands the decoder, per image, a base stream (the final merger output) and three DeepStack streams
(mergers at vision blocks 8 / 16 / 24), all at merged-token resolution: one row per 2x2 patch group, in raster
order over the merged grid (H/2 x W/2 for an image grid (1, H, W)). P_k is adaptive average pooling of that grid
to a smaller grid (ceil(H2/s) x ceil(W2/s), s = 2 or 4), applied with the SAME map to every stream, so the pooled
image keeps the four-stream interface and its visual placeholders / M-RoPE positions come from the pooled grid
(1, 2 h', 2 w'). The full-grid setting is the identity (tested). Pooling is not prefix truncation: pool4 is not a
prefix of pool2.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

LEVELS = ("full", "pool2", "pool4", "text", "placeholder")   # the training bank, richest first
VISUAL_LEVELS = ("full", "pool2", "pool4")
SCALE = {"full": 1, "pool2": 2, "pool4": 4}


def merged_hw(grid_thw, merge: int = 2) -> tuple[int, int]:
    t, h, w = (int(v) for v in grid_thw)
    assert t == 1, "images only"
    return h // merge, w // merge


def pooled_hw(h2: int, w2: int, scale: int) -> tuple[int, int]:
    return max(1, math.ceil(h2 / scale)), max(1, math.ceil(w2 / scale))


def level_tokens(grid_thw, level: str, merge: int = 2) -> int:
    """Visual tokens of an image shown at `level` (0 for text / placeholder)."""
    if level not in VISUAL_LEVELS:
        return 0
    h2, w2 = merged_hw(grid_thw, merge)
    hp, wp = pooled_hw(h2, w2, SCALE[level])
    return hp * wp


def pool_stream(x: torch.Tensor, h2: int, w2: int, hp: int, wp: int) -> torch.Tensor:
    """[h2*w2, d] raster rows -> [hp*wp, d] by adaptive average pooling (differentiable, no parameters)."""
    if (hp, wp) == (h2, w2):
        return x
    d = x.shape[-1]
    g = x.T.reshape(1, d, h2, w2)
    p = F.adaptive_avg_pool2d(g.float(), (hp, wp)).to(x.dtype)
    return p.reshape(d, hp * wp).T


def pool_image(base: torch.Tensor, deeps: list[torch.Tensor], grid_thw, level: str, merge: int = 2):
    """(pooled base, pooled deepstack list, pooled grid (1, merge*hp, merge*wp))."""
    h2, w2 = merged_hw(grid_thw, merge)
    assert base.shape[0] == h2 * w2, (base.shape, grid_thw)
    hp, wp = pooled_hw(h2, w2, SCALE[level])
    return (pool_stream(base, h2, w2, hp, wp), [pool_stream(d, h2, w2, hp, wp) for d in deeps],
            (1, merge * hp, merge * wp))
