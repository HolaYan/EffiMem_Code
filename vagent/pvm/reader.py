"""Feed PVM memories to the FROZEN Qwen3-VL reader (HF transformers) for training, with gradients flowing
back into the encoder only.

How: Qwen3VLModel.forward computes image features through `get_image_features` and then only uses its
outputs (per-image embeddings scattered into the image placeholder tokens, plus the DeepStack features
added at early decoder layers). `inject_images` replaces that function for one forward pass by a closure
that returns, image by image in prompt order, either
  * a real screenshot's features from the frozen vision tower (no grad), or
  * a memory: the encoder output Z[:k] split into the base slot and the DeepStack slots (with grad).
Memory placeholders use grid `grid_for(k)` (k merged tokens), so 3-D RoPE positions are well defined.

`expand_image_pads` builds the token sequence: the chat template emits one <|image_pad|> per image; it is
expanded to that image's token count (real: from its grid; memory: k).
"""
from __future__ import annotations

import contextlib

import torch


def split_paths(z: torch.Tensor, n_paths: int) -> list[torch.Tensor]:
    """[k, n_paths * d] -> [base, deepstack_1, ..., deepstack_{n_paths-1}], each [k, d]."""
    return list(z.chunk(n_paths, dim=-1))


@contextlib.contextmanager
def inject_images(model, items: list):
    """items: per image in prompt order, ("real", (base [n,d], [deep_1..]) ) or ("mem", z [k, n_paths*d]).
    Within the block, the model's get_image_features returns exactly these, ignoring pixel_values."""
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    inner = model.model if hasattr(model, "model") and hasattr(model.model, "get_image_features") else model
    n_deep = None
    bases, deeps = [], []
    for kind, payload in items:
        if kind == "real":
            base, deep = payload
        else:
            n_paths = 1 + (n_deep if n_deep is not None else _n_deep(inner))
            parts = split_paths(payload, n_paths)
            base, deep = parts[0], parts[1:]
        n_deep = len(deep)
        bases.append(base)
        deeps.append(deep)
    deep_cat = [torch.cat([d[i] for d in deeps], 0) for i in range(n_deep or 0)]

    def fake(pixel_values, image_grid_thw=None, **kw):
        out = BaseModelOutputWithPooling(pooler_output=tuple(bases))
        out.deepstack_features = deep_cat
        return out

    orig = inner.get_image_features
    inner.get_image_features = fake
    try:
        yield
    finally:
        inner.get_image_features = orig


def _n_deep(inner) -> int:
    return len(getattr(inner.visual, "deepstack_visual_indexes", []) or
               getattr(inner.config.vision_config, "deepstack_visual_indexes", []))


@torch.no_grad()
def real_features(model, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
    """Frozen vision tower -> per image (base [n, d], [deepstack_i [n, d]])."""
    inner = model.model if hasattr(model, "model") and hasattr(model.model, "visual") else model
    out = inner.visual(pixel_values.to(inner.visual.dtype), grid_thw=grid_thw, return_dict=True)
    sizes = (grid_thw.prod(-1) // inner.visual.spatial_merge_size ** 2).tolist()
    bases = torch.split(out.pooler_output, sizes)
    deeps = [torch.split(d, sizes) for d in out.deepstack_features]
    return [(bases[i], [d[i] for d in deeps]) for i in range(len(sizes))]


def expand_image_pads(text: str, counts: list[int], pad: str = "<|image_pad|>") -> str:
    """Replace the i-th single image pad by counts[i] pads."""
    parts = text.split(pad)
    assert len(parts) == len(counts) + 1, (len(parts) - 1, len(counts))
    out = [parts[0]]
    for n, rest in zip(counts, parts[1:]):
        out.append(pad * n + rest)
    return "".join(out)


def mm_token_type_ids(input_ids: torch.Tensor, image_token_id: int) -> torch.Tensor:
    """Per-token modality ids the HF Qwen3-VL needs for M-RoPE: 1 = image placeholder, 0 = text."""
    return (input_ids == image_token_id).long()
