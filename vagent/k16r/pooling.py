"""k16: a retired page as 16 visual tokens (docs/compact-visual-memory-method.md §2).

Native features of a page = per merged token [pooler_output, deepstack_1, deepstack_2, deepstack_3] concatenated
(4 x 4096 = 16384 for Qwen3-VL-8B), in raster order over the merged h x w grid. k16 = 4 x 4 adaptive average pooling
of that grid, the same map for all four streams: bin i covers rows i*h//4 : ((i+1)*h+3)//4 (columns alike), which is
exactly torch's adaptive_avg_pool2d binning. The pooled page is passed with image_grid_thw [1, 8, 8] (merge 2 ->
4 x 4 merged tokens), so its M-RoPE positions come from a 4 x 4 grid.
"""
from __future__ import annotations

import torch

from vagent.vision.pooling import pool_stream

K = 16
K_SIDE = 4
K_GRID = (1, 8, 8)            # image_grid_thw of a k16 / k16R page (pre-merge units)


def merged_hw(grid) -> tuple[int, int]:
    t, h, w = (int(v) for v in grid)
    assert t == 1, grid
    return h // 2, w // 2


def pool_k16(native: torch.Tensor, grid) -> torch.Tensor:
    """[h2*w2, D] native features of one page -> [16, D]. Pooling runs in fp32 and returns the input dtype."""
    h2, w2 = merged_hw(grid)
    assert native.shape[0] == h2 * w2, (native.shape, grid)
    assert min(h2, w2) >= K_SIDE, f"page grid {h2}x{w2} smaller than 4x4"
    return pool_stream(native, h2, w2, K_SIDE, K_SIDE)


def bins(n: int, k: int = K_SIDE) -> list[tuple[int, int]]:
    """The row (or column) ranges of the k bins over n merged rows: [i*n//k, ((i+1)*n+k-1)//k)."""
    return [(i * n // k, ((i + 1) * n + k - 1) // k) for i in range(k)]
