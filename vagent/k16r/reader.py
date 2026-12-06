"""VisionReader: the frozen Qwen3-VL-8B reader with injected per-page visual features (docs/compact-visual-memory-method.md §1).

Visual injection: each page is ONE <|image_pad|> in the chat template, expanded to that page's token count; every
page gets its own image_grid_thw (native pages their own grid, k16 / k16R pages [1, 8, 8]); `get_image_features` is
replaced for the duration of a call by a closure that returns the precomputed base + 3 DeepStack features
(vagent/pvm/reader.py: inject_images, made robust here to the two transformers layouts of `deepstack_features`).
mm_token_type_ids marks the image tokens (needed by the HF Qwen3-VL M-RoPE).

Page features are always [n_tokens, 4 x d] with the streams concatenated in the order [base, deepstack x 3].
"""
from __future__ import annotations

import contextlib
import functools
import inspect
import io
from dataclasses import dataclass

import torch

from vagent.k16r import data as D
from vagent.pvm.reader import expand_image_pads, mm_token_type_ids


@dataclass
class Page:
    feats: torch.Tensor          # [n_merged_tokens, 4 x d] native features (possibly on CPU: offloaded)
    grid: tuple                  # image_grid_thw (1, h, w)


@dataclass
class Inputs:
    input_ids: torch.Tensor      # [1, L]
    grid: torch.Tensor           # [n_pages, 3]
    feats: list                  # per page [k_j, 4 x d], prompt order
    spans: list                  # per page (first image token index, end) in input_ids
    n_prompt: int


@functools.lru_cache(None)
def _per_image_deepstack(cls) -> bool:
    """True if this transformers version concatenates per-image DeepStack tuples inside forward (>= 5.2x);
    False if it expects one already concatenated tensor per level (the layout vagent/pvm/reader.py was written for)."""
    try:
        src = inspect.getsource(cls.forward)
    except (OSError, TypeError):
        return True
    return "for feat in deepstack_image_embeds" in src


def n_deepstack(model) -> int:
    inner = model.model
    return len(getattr(inner.visual, "deepstack_visual_indexes", None) or inner.config.vision_config.deepstack_visual_indexes)


@contextlib.contextmanager
def inject(model, feats: list):
    """Within the block, model.model.get_image_features returns these per-page features (ignoring pixel_values)."""
    from transformers.modeling_outputs import BaseModelOutputWithPooling
    inner = model.model
    n_paths = 1 + n_deepstack(model)
    parts = [f.chunk(n_paths, dim=-1) for f in feats]
    bases = tuple(p[0] for p in parts)
    per_image = _per_image_deepstack(type(inner))
    if per_image:
        deep = [tuple(p[1 + i] for p in parts) for i in range(n_paths - 1)]
    else:
        deep = [torch.cat([p[1 + i] for p in parts], 0) for i in range(n_paths - 1)]

    def fake(pixel_values, image_grid_thw=None, **kw):
        out = BaseModelOutputWithPooling(pooler_output=bases)
        out.deepstack_features = deep
        return out

    orig = inner.get_image_features
    inner.get_image_features = fake
    try:
        yield
    finally:
        inner.get_image_features = orig


def image_spans(ids: torch.Tensor, image_token_id: int) -> list[tuple[int, int]]:
    """[(start, end)] of the maximal runs of image tokens in a 1-D id tensor, in order."""
    m = (ids == image_token_id).tolist()
    spans, i = [], 0
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]:
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


@torch.no_grad()
def encode_pages_with(visual, image_processor, pages: list, device, dtype, chunk: int = 4,
                      offload: list | None = None) -> list[Page]:
    """Shared by the HF reader and the vLLM client (vision tower only): pages (image bytes) -> [Page]."""
    from PIL import Image
    out: list[Page] = []
    off = set(offload or [])
    for s in range(0, len(pages), chunk):
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in pages[s:s + chunk]]
        enc = image_processor(images=imgs, return_tensors="pt")
        pv = enc["pixel_values"].to(device, visual.dtype)
        grid = enc["image_grid_thw"].to(device)
        vo = visual(pv, grid_thw=grid, return_dict=True)
        sizes = (grid.prod(-1) // visual.spatial_merge_size ** 2).tolist()
        cat = torch.cat([vo.pooler_output] + list(vo.deepstack_features), dim=-1).to(dtype)
        for i, f in enumerate(torch.split(cat, sizes)):
            f = f.contiguous()
            if s + i in off:
                f = f.to("cpu")
            out.append(Page(f, tuple(int(v) for v in grid[i].tolist())))
    return out


def set_pixel_limits(image_processor, min_pixels: int, max_pixels: int):
    image_processor.min_pixels, image_processor.max_pixels = min_pixels, max_pixels
    if isinstance(getattr(image_processor, "size", None), dict):
        image_processor.size = {**image_processor.size, "shortest_edge": min_pixels, "longest_edge": max_pixels}


class VisionReader:
    def __init__(self, model, processor, device="cuda", dtype=torch.bfloat16, min_pixels: int = D.MIN_PIXELS,
                 max_pixels: int = D.MAX_PIXELS, encode_chunk: int = 4):
        self.model, self.proc, self.device, self.dtype = model, processor, device, dtype
        self.tok = processor.tokenizer
        set_pixel_limits(processor.image_processor, min_pixels, max_pixels)
        self.image_token_id = model.config.image_token_id
        self.vision_end_id = model.config.vision_end_token_id
        self.im_end = "<|im_end|>"
        self.encode_chunk = encode_chunk
        for p in model.parameters():
            p.requires_grad_(False)

    # ---- vision ---------------------------------------------------------------------------------------
    def encode_pages(self, pages: list, offload: list | None = None) -> list[Page]:
        """Every page once through the frozen vision tower -> native features [n, 4 x d] (+ grid). Pages whose
        index is in `offload` are moved to CPU (restore-1 brings one back)."""
        return encode_pages_with(self.model.model.visual, self.proc.image_processor, pages, self.device, self.dtype,
                                 self.encode_chunk, offload)

    # ---- prompt ---------------------------------------------------------------------------------------
    def build(self, question: str, texts: dict, feats: list, grids: list) -> Inputs:
        """Prompt ids for one question with per-page visual features (feats[j] [k_j, 4 x d], grids[j])."""
        n = len(feats)
        msgs = D.messages(question, n, texts)
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt = expand_image_pads(prompt, [int(f.shape[0]) for f in feats])
        ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        spans = image_spans(ids[0], self.image_token_id)
        assert len(spans) == n and all(e - s == f.shape[0] for (s, e), f in zip(spans, feats)), "image span mismatch"
        feats = [f.to(self.device, self.dtype) for f in feats]
        grid = torch.tensor([list(g) for g in grids], dtype=torch.long)
        return Inputs(ids, grid, feats, spans, int(ids.shape[1]))

    def text_signature(self, inp: Inputs) -> str:
        """sha256 of the prompt ids with every page's image tokens collapsed to one: equal across conditions iff the
        text is identical (the spec's text_sha256 check)."""
        import hashlib
        ids = inp.input_ids[0].tolist()
        out, prev = [], None
        for t in ids:
            if t == self.image_token_id and prev == self.image_token_id:
                continue
            out.append(t)
            prev = t
        return hashlib.sha256(str(out).encode()).hexdigest()

    def _kw(self, ids: torch.Tensor, grid: torch.Tensor) -> dict:
        return dict(input_ids=ids.to(self.device), pixel_values=torch.zeros(1, 1, device=self.device),
                    image_grid_thw=grid.to(self.device),
                    mm_token_type_ids=mm_token_type_ids(ids, self.image_token_id).to(self.device))

    # ---- reading --------------------------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, inp: Inputs, max_new_tokens: int = 128) -> tuple[str, int]:
        """Greedy answer (at most 128 new tokens), decoded with skip_special_tokens and stripped; also returns the
        number of generated tokens."""
        kw = self._kw(inp.input_ids, inp.grid)
        with inject(self.model, inp.feats):
            out = self.model.generate(**kw, attention_mask=torch.ones_like(kw["input_ids"]),
                                      max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                                      temperature=None, top_p=None, top_k=None)
        new = out[0, inp.input_ids.shape[1]:]
        return self.tok.decode(new, skip_special_tokens=True).strip(), int(new.shape[0])

    def target_ids(self, answer: str) -> torch.Tensor:
        return self.tok(answer + self.im_end, add_special_tokens=False, return_tensors="pt").input_ids

    def target_logits(self, inp: Inputs, answer: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Teacher forcing of answer + <|im_end|> after the generation prompt: fp32 logits at the positions that
        predict the target tokens [n_t, V], and the target ids [n_t]. Differentiable w.r.t. inp.feats."""
        t = self.target_ids(answer)
        ids = torch.cat([inp.input_ids, t], 1)
        n_t = t.shape[1]
        grid = inp.grid
        kw = self._kw(ids, grid)
        with inject(self.model, inp.feats):
            out = self.model(**kw, logits_to_keep=n_t + 1, use_cache=False)
        logits = out.logits[0, :-1].float()
        return logits, t[0].to(logits.device)

    @torch.no_grad()
    def nll(self, inp: Inputs, answer: str) -> float:
        """Mean CE over the gold target tokens (answer + <|im_end|>)."""
        logits, t = self.target_logits(inp, answer)
        return float(torch.nn.functional.cross_entropy(logits, t))

    @torch.no_grad()
    def hidden(self, inp: Inputs, layers: list[int]) -> dict:
        """Decoder outputs of the given 0-based blocks over the prompt: {block: [L, H]} (hidden_states[b + 1])."""
        kw = self._kw(inp.input_ids, inp.grid)
        with inject(self.model, inp.feats):
            out = self.model(**kw, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        hs = out.hidden_states
        return {b: hs[b + 1][0] for b in layers}

    def n_layers(self) -> int:
        return int(self.model.config.text_config.num_hidden_layers)
