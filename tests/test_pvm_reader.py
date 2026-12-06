"""PVM reader injection on a TINY random Qwen3-VL (CPU): real-image path unchanged, memories reach the
decoder (base + DeepStack), gradients flow back to the memory but the reader stays frozen."""
from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")

from vagent.pvm.encoder import grid_for  # noqa: E402
from vagent.pvm.reader import expand_image_pads, inject_images, mm_token_type_ids, real_features  # noqa: E402

IMG, VS, VE = 151655, 151652, 151653


def tiny():
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    cfg = Qwen3VLConfig(
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           patch_size=16, spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64,
                           deepstack_visual_indexes=[0, 1]),
        text_config=dict(hidden_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                         intermediate_size=128, vocab_size=151936, head_dim=16,
                         rope_scaling={"rope_type": "default", "mrope_section": [2, 3, 3], "mrope_interleaved": True}))
    torch.manual_seed(0)
    m = Qwen3VLForConditionalGeneration(cfg).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _ids(counts):
    seq = [10, 11]
    for n in counts:
        seq += [VS] + [IMG] * n + [VE, 12]
    return torch.tensor([seq + [13, 14]])


def test_expand_image_pads():
    assert expand_image_pads("a<|image_pad|>b<|image_pad|>c", [2, 1]) == "a<|image_pad|><|image_pad|>b<|image_pad|>c"


def test_real_path_unchanged_and_memory_trains():
    m = tiny()
    grid = torch.tensor([[1, 4, 4]])                    # 16 patches -> 4 merged tokens
    pv = torch.randn(16, 3 * 2 * 16 * 16)
    ids = _ids([4])
    with torch.no_grad():
        tt = mm_token_type_ids(ids, IMG)
        ref = m(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=tt).logits
        feats = real_features(m, pv, grid)
        with inject_images(m, [("real", feats[0])]):
            same = m(input_ids=ids, pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=tt).logits
    assert torch.allclose(ref, same, atol=1e-5)          # injection of real features = normal path

    k = 8
    n_paths = 1 + len(feats[0][1])
    z = torch.randn(k, n_paths * 64, requires_grad=True)
    ids2 = _ids([4, k])
    grids = torch.tensor([[1, 4, 4], list(grid_for(k))])
    with inject_images(m, [("real", feats[0]), ("mem", z)]):
        out = m(input_ids=ids2, pixel_values=pv, image_grid_thw=grids, labels=ids2,
                mm_token_type_ids=mm_token_type_ids(ids2, IMG))
    out.loss.backward()
    assert z.grad is not None and z.grad.abs().sum() > 0                     # memory gets gradients
    assert z.grad[:, 64:].abs().sum() > 0                                    # ... including DeepStack slots
    assert all(p.grad is None for p in m.parameters())                       # reader frozen
