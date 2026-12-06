"""PVM encoder: shapes, prefix invariance (one encoding serves every budget), masking, grids."""
from __future__ import annotations

import pytest
import torch

from vagent.pvm.encoder import GROUPS, LEVELS, PVMEncoder, grid_for, group_causal_mask


def _enc():
    torch.manual_seed(0)
    return PVMEncoder(d_in=64, d_txt=32, d=32, heads=4, mlp=64, d_out=16).eval()   # tiny, same structure


def test_shapes_and_paths():
    e = _enc()
    z = e(torch.randn(2, 10, 64), txt=torch.randn(2, 5, 32))
    assert z.shape == (2, 64, 4 * 16)
    assert e.truncate(z, 16).shape == (2, 16, 64)
    with pytest.raises(ValueError):
        e.truncate(z, 12)


def test_prefix_invariance_one_encoding_serves_every_budget():
    """Changing the queries of later groups must not change earlier outputs."""
    e = _enc()
    vis, txt = torch.randn(1, 10, 64), torch.randn(1, 5, 32)
    with torch.no_grad():
        z0 = e(vis, txt=txt)
        e.queries[16:] += torch.randn_like(e.queries[16:])     # perturb groups 3-4 (positions 16..63)
        z1 = e(vis, txt=txt)
    assert torch.allclose(z0[:, :16], z1[:, :16], atol=1e-6)
    assert not torch.allclose(z0[:, 16:], z1[:, 16:])


def test_group_mask():
    m = group_causal_mask()
    assert not m[0, 7] and m[0, 8]          # group 0 sees itself, not group 1
    assert not m[20, 0] and not m[20, 31] and m[20, 32]
    assert sum(GROUPS) == 64 and LEVELS == (8, 16, 32, 64)


def test_padding_is_ignored():
    e = _enc()
    vis = torch.randn(1, 6, 64)
    padded = torch.cat([vis, torch.randn(1, 4, 64) * 100], 1)
    mask = torch.tensor([[True] * 6 + [False] * 4])
    with torch.no_grad():
        assert torch.allclose(e(vis), e(padded, vis_mask=mask), atol=1e-5)


def test_gradient_reaches_the_encoder():
    e = _enc().train()
    e(torch.randn(2, 10, 64), txt=torch.randn(2, 3, 32))[:, :8].pow(2).mean().backward()
    assert e.queries.grad is not None and e.queries.grad[:8].abs().sum() > 0
    assert e.queries.grad[8:].abs().sum() == 0          # positions 8.. unused by an 8-token budget


@pytest.mark.parametrize("k", LEVELS)
def test_grid_for_gives_k_tokens(k):
    t, h, w = grid_for(k)
    assert t * h * w // 4 == k and h % 2 == 0 and w % 2 == 0
