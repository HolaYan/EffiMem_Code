"""Reader families for the vision-LoRA attribution experiment (v12, 2026-10-29): InternVL3.5-8B and Idefics3-8B next
to Qwen3-VL-8B (whose path stays in vagent/vision/train.py as it ran for the v9/v10 rows).

A family object knows, for its reader: (1) how to load model + tokenizer; (2) which vision linears the LoRA targets
(the last four vision blocks, as for Qwen); (3) how an image becomes decoder-facing visual tokens - InternVL: dynamic
448 px tiles (+ thumbnail) -> 256 tokens per tile after pixel shuffle and mlp1; Idefics3: 364 px crops + a global view
-> 169 tokens per sub-image after pixel shuffle and the connector; (4) the fixed pooling operator P_s on that grid:
adaptive average pooling of EVERY tile's / sub-image's token grid by s = 2 or 4 (16x16 -> 8x8 -> 4x4 for InternVL,
13x13 -> 7x7 -> 4x4 for Idefics3), the same map for every tile, so a pooled image keeps the family's own prompt
interface (<img>...</img>, <fake><row_i_col_j>...) with fewer placeholders per tile; (5) the prompt string with the
right number of image placeholders per image; (6) the frozen-decoder forward on injected visual tokens, returning the
tail logits only (full-vocabulary logits over a 20K-token prompt would not fit).

Both families are served in text tool mode (OpenHands in-context function calling): InternVL's chat template has no
tool slot, Idefics3 has no tool-calling training. Training therefore renders the same converted messages
(vagent.vision.data.build_messages(tool_mode="text")).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vagent.vision.pooling import SCALE, VISUAL_LEVELS

FAMILIES = ("qwen3vl", "internvl", "idefics3", "kimivl")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def family_of(model: str) -> str:
    m = model.lower()
    if "internvl" in m:
        return "internvl"
    if "idefics3" in m:
        return "idefics3"
    if "kimi-vl" in m or "kimi_vl" in m:
        return "kimivl"
    return "qwen3vl"


def make_family(name: str, model_path: str, max_dynamic_patch: int = 6, longest_edge: int = 1092):
    if name == "internvl":
        return InternVLFamily(model_path, max_dynamic_patch=max_dynamic_patch)
    if name == "idefics3":
        return Idefics3Family(model_path, longest_edge=longest_edge)
    if name == "kimivl":
        return KimiVLFamily(model_path)
    raise ValueError(f"no family object for {name!r} (qwen3vl uses the trainer's own path)")


def pooled_count(side: int, scale: int) -> int:
    k = max(1, math.ceil(side / scale))
    return k * k


def pool_grid(feats: torch.Tensor, n: int, side: int, scale: int) -> torch.Tensor:
    """[n * side * side, d] (n tiles / sub-images, raster order within each) -> every tile's side x side grid pooled
    to ceil(side / scale)^2 by adaptive average pooling -> [n * k, d]. scale 1 is the identity."""
    if scale == 1:
        return feats
    d = feats.shape[-1]
    assert feats.shape[0] == n * side * side, (feats.shape, n, side)
    x = feats.reshape(n, side, side, d).permute(0, 3, 1, 2)
    k = max(1, math.ceil(side / scale))
    x = F.adaptive_avg_pool2d(x.float(), (k, k)).to(feats.dtype)
    return x.permute(0, 2, 3, 1).reshape(n * k * k, d)


@dataclass
class Encoded:
    """Vision-encoder inputs of one decision point."""
    tensors: dict
    n_sub: list[int]                 # tiles / sub-images per image
    layout: list[tuple[int, int]]    # per image: InternVL (cols, rows) of tiles; Idefics3 (rows, cols) of crops


def _pil(images: list) -> list:
    from PIL import Image
    import io
    out = []
    for im in images:
        if isinstance(im, (bytes, bytearray)):
            with Image.open(io.BytesIO(im)) as x:
                out.append(x.convert("RGB"))
        elif isinstance(im, str):
            with Image.open(im) as x:
                out.append(x.convert("RGB"))
        else:
            out.append(im.convert("RGB"))
    return out


def copy_repo_files(model_path: str, out: str, skip_suffixes=(".safetensors", ".bin", ".index.json", ".pt")) -> list[str]:
    """Copy the checkpoint's non-weight files (tokenizer, processor configs, chat template, remote code) that the merged
    directory does not have yet, so vLLM can serve it like the original."""
    import shutil
    from pathlib import Path

    from huggingface_hub import snapshot_download
    if Path(model_path).is_dir():
        src = Path(model_path)
    else:
        try:
            src = Path(snapshot_download(model_path, local_files_only=True))
        except Exception:   # snapshot lacks repo files we never need (README.md, .gitattributes): use the cached revision
            from huggingface_hub.constants import HF_HUB_CACHE
            repo = Path(HF_HUB_CACHE) / f"models--{model_path.replace('/', '--')}"
            src = repo / "snapshots" / (repo / "refs" / "main").read_text().strip()
    dst = Path(out)
    copied = []
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(skip_suffixes) and not (dst / f.name).exists():
            shutil.copy(f, dst / f.name)
            copied.append(f.name)
    return copied


class InternVLFamily:
    name = "internvl"
    side = 16                       # 448 / 14 patches, pixel shuffle 0.5 -> 16 x 16 = 256 tokens per tile
    n_vision_blocks = 24
    default_blocks = (20, 21, 22, 23)
    tool_mode = "text"

    def __init__(self, model_path: str, max_dynamic_patch: int = 6, image_size: int = 448):
        self.model_path, self.max_dynamic_patch, self.image_size = model_path, int(max_dynamic_patch), int(image_size)
        self.tok = None
        self.image_token_id = None

    # ---- model -------------------------------------------------------------------------------------------------
    @staticmethod
    def _patch_post_init(model_path: str) -> None:
        """InternVLChatModel.__init__ never calls post_init(); transformers 5.x reads attributes post_init sets
        (all_tied_weights_keys, ...) while loading. post_init initialises no weights, so calling it after the
        remote __init__ is safe (2026-10-30: job 21366008 died on the missing timm, a CPU check then on this)."""
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cls = get_class_from_dynamic_module("modeling_internvl_chat.InternVLChatModel", model_path)
        if getattr(cls, "_vagent_post_init", False):
            return
        orig = cls.__init__

        def __init__(self, *a, **k):
            orig(self, *a, **k)
            self.post_init()
        cls.__init__ = __init__
        cls._vagent_post_init = True

    def load(self, dtype=torch.bfloat16, device="cuda"):
        from transformers import AutoModel
        self._patch_post_init(self.model_path)
        model = AutoModel.from_pretrained(self.model_path, trust_remote_code=True, dtype=dtype).to(device).eval()
        lm = model.language_model
        try:
            lm.set_attn_implementation("sdpa")
        except Exception:
            pass
        lm.config._attn_implementation = "sdpa"       # the remote code picks eager when flash-attn is missing
        lm.config.use_cache = False
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # the remote vision encoder checkpoints with the reentrant API, which gives LoRA parameters inside a block
        # whose input needs no gradient NO gradient; the tower is small, keep its activations instead
        model.vision_model.encoder.gradient_checkpointing = False
        self.tokenizer()
        model.img_context_token_id = self.image_token_id
        return model, self.tok

    def tokenizer(self):
        if self.tok is None:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            self.image_token_id = int(self.tok.convert_tokens_to_ids("<IMG_CONTEXT>"))
        return self.tok

    def lora_regex(self, blocks) -> str:
        b = "|".join(str(i) for i in blocks)
        return rf".*vision_model\.encoder\.layers\.({b})\.(attn\.qkv|attn\.proj|mlp\.fc1|mlp\.fc2)"

    def save_aux(self, out: str) -> None:
        self.tokenizer().save_pretrained(out)
        copy_repo_files(self.model_path, out)

    # ---- images -> tiles -----------------------------------------------------------------------------------------
    def grid(self, width: int, height: int) -> tuple[int, int]:
        from vagent.core.vision import internvl_grid
        return internvl_grid(width, height, self.max_dynamic_patch, 1, self.image_size)

    def n_tiles(self, width: int, height: int) -> int:
        c, r = self.grid(width, height)
        return c * r + (1 if c * r > 1 else 0)

    def level_tokens(self, width: int, height: int) -> dict[str, int]:
        t = self.n_tiles(width, height)
        return {lvl: t * pooled_count(self.side, SCALE[lvl]) for lvl in VISUAL_LEVELS}

    def pixels(self, images: list) -> Encoded:
        """Dynamic tiling as the InternVL loader (and vLLM) does it: resize to cols x rows tiles of `image_size`,
        crop in raster order, append a thumbnail of the whole image when there is more than one tile; ImageNet
        normalisation; bicubic resampling."""
        import numpy as np
        from PIL import Image
        S = self.image_size
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        tiles, n_sub, layout = [], [], []
        for im in _pil(images):
            w, h = im.size
            cols, rows = self.grid(w, h)
            big = im.resize((cols * S, rows * S), Image.BICUBIC)
            crops = [big.crop(((i % cols) * S, (i // cols) * S, (i % cols + 1) * S, (i // cols + 1) * S))
                     for i in range(cols * rows)]
            if cols * rows > 1:
                crops.append(im.resize((S, S), Image.BICUBIC))
            for c in crops:
                x = torch.from_numpy(np.asarray(c, dtype=np.float32) / 255.0).permute(2, 0, 1)
                tiles.append((x - mean) / std)
            n_sub.append(len(crops))
            layout.append((cols, rows))
        return Encoded({"pixel_values": torch.stack(tiles)}, n_sub, layout)

    def encode(self, model, enc: Encoded, device, dtype) -> list[tuple[torch.Tensor, int]]:
        """Per image ([tiles * 256, d_llm], tiles): vision tower -> pixel shuffle -> mlp1 (gradient if enabled)."""
        pv = enc.tensors["pixel_values"].to(device=device, dtype=dtype)
        feats = model.extract_feature(pv)                       # [tiles, 256, d_llm]
        out, i = [], 0
        for n in enc.n_sub:
            out.append((feats[i:i + n].reshape(n * self.side * self.side, -1), n))
            i += n
        return out

    def pool(self, feats: torch.Tensor, n: int, level: str, layout=None) -> torch.Tensor:
        return pool_grid(feats, n, self.side, SCALE[level])

    # ---- prompt and forward ---------------------------------------------------------------------------------------
    def prompt(self, msgs: list[dict], enc: Encoded | None, counts: list[int], generation: bool) -> str:
        """Chat template, then the i-th `<image>` placeholder -> <img> + <IMG_CONTEXT> x counts[i] + </img>."""
        tok = self.tokenizer()
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=generation)
        parts = s.split("<image>")
        assert len(parts) == len(counts) + 1, (len(parts) - 1, len(counts))
        out = [parts[0]]
        for k, rest in zip(counts, parts[1:]):
            out.append("<img>" + "<IMG_CONTEXT>" * int(k) + "</img>" + rest)
        return "".join(out)

    def forward(self, model, ids: torch.Tensor, feats: torch.Tensor | None, n_tail: int) -> torch.Tensor:
        lm = model.language_model
        emb = lm.get_input_embeddings()(ids)
        if feats is not None:
            mask = (ids == self.image_token_id).unsqueeze(-1)
            assert int(mask.sum()) == feats.shape[0], (int(mask.sum()), feats.shape[0])
            emb = emb.masked_scatter(mask, feats.to(emb.dtype))
        h = lm.model(inputs_embeds=emb, use_cache=False).last_hidden_state
        return lm.lm_head(h[:, -n_tail:])


class Idefics3Family:
    name = "idefics3"
    side = 13                       # 364 / 14 = 26 patches, pixel shuffle 2 -> 13 x 13 = 169 tokens per sub-image
    n_vision_blocks = 27
    default_blocks = (23, 24, 25, 26)
    tool_mode = "text"

    def __init__(self, model_path: str, longest_edge: int = 1092):
        self.model_path, self.longest_edge = model_path, int(longest_edge)
        self.proc = self.tok = None
        self.image_token_id = None
        self._layout_cache: dict[tuple[int, int], tuple[int, int]] = {}

    # ---- model -------------------------------------------------------------------------------------------------
    def processor(self):
        if self.proc is None:
            from transformers import AutoProcessor
            self.proc = AutoProcessor.from_pretrained(self.model_path, size={"longest_edge": self.longest_edge})
            self.tok = self.proc.tokenizer
            self.image_token_id = int(self.tok.convert_tokens_to_ids(self.proc.image_token))
        return self.proc

    def tokenizer(self):
        self.processor()
        return self.tok

    def load(self, dtype=torch.bfloat16, device="cuda"):
        from transformers import AutoModelForImageTextToText
        self.processor()
        model = AutoModelForImageTextToText.from_pretrained(self.model_path, dtype=dtype).to(device).eval()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert int(model.config.image_token_id) == self.image_token_id
        return model, self.tok

    def lora_regex(self, blocks) -> str:
        b = "|".join(str(i) for i in blocks)
        return rf".*vision_model\.encoder\.layers\.({b})\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|mlp\.(fc1|fc2))"

    def save_aux(self, out: str) -> None:
        self.processor().save_pretrained(out)
        copy_repo_files(self.model_path, out)

    # ---- images -> crops -----------------------------------------------------------------------------------------
    def layout(self, width: int, height: int) -> tuple[int, int]:
        """(rows, cols) of the crops the processor makes for this image size ((0, 0): no splitting), + 1 global view."""
        key = (int(width), int(height))
        if key not in self._layout_cache:
            from PIL import Image
            ip = self.processor().image_processor
            out = ip(images=[[Image.new("RGB", key, (0, 0, 0))]], return_tensors="pt", return_row_col_info=True)
            self._layout_cache[key] = (int(out["rows"][0][0]), int(out["cols"][0][0]))
        return self._layout_cache[key]

    @staticmethod
    def _n_sub(rows: int, cols: int) -> int:
        return rows * cols + 1 if (rows or cols) else 1

    def n_sub(self, width: int, height: int) -> int:
        return self._n_sub(*self.layout(width, height))

    def level_tokens(self, width: int, height: int) -> dict[str, int]:
        n = self.n_sub(width, height)
        return {lvl: n * pooled_count(self.side, SCALE[lvl]) for lvl in VISUAL_LEVELS}

    def pixels(self, images: list) -> Encoded:
        ip = self.processor().image_processor
        out = ip(images=[_pil(images)], return_tensors="pt", return_row_col_info=True)
        rows = [int(r) for r in out["rows"][0]]
        cols = [int(c) for c in out["cols"][0]]
        n_sub = [self._n_sub(r, c) for r, c in zip(rows, cols)]
        return Encoded({"pixel_values": out["pixel_values"], "pixel_attention_mask": out["pixel_attention_mask"]},
                       n_sub, list(zip(rows, cols)))

    def encode(self, model, enc: Encoded, device, dtype) -> list[tuple[torch.Tensor, int]]:
        """Per image ([n_sub * 169, d_llm], n_sub): SigLIP tower -> pixel shuffle -> connector (gradient if enabled)."""
        pv = enc.tensors["pixel_values"].to(device=device, dtype=dtype)
        pam = enc.tensors["pixel_attention_mask"].to(device)
        feats = model.model.get_image_features(pixel_values=pv, pixel_attention_mask=pam).pooler_output   # [n_sub, 169, d]
        out, i = [], 0
        for n in enc.n_sub:
            out.append((feats[i:i + n].reshape(n * self.side * self.side, -1), n))
            i += n
        assert i == feats.shape[0], (i, feats.shape)
        return out

    def pool(self, feats: torch.Tensor, n: int, level: str, layout=None) -> torch.Tensor:
        return pool_grid(feats, n, self.side, SCALE[level])

    # ---- prompt and forward ---------------------------------------------------------------------------------------
    def image_string(self, k_per_sub: int, rows: int, cols: int) -> str:
        """The processor's own expansion of one image (processing_idefics3.replace_image_token) with k placeholders
        per sub-image instead of 169."""
        p = self.processor()
        fake, img, glob = p.fake_image_token, p.image_token, p.global_image_tag
        if rows == 0 and cols == 0:
            return fake + glob + img * k_per_sub + fake
        s = ""
        for r in range(rows):
            for c in range(cols):
                s += fake + f"<row_{r + 1}_col_{c + 1}>" + img * k_per_sub
            s += "\n"
        return s + "\n" + fake + glob + img * k_per_sub + fake

    @staticmethod
    def as_parts(msgs: list[dict]) -> list[dict]:
        """The Idefics3 template iterates every message's content as parts: string contents render EMPTY. The
        harness sends list contents (OpenHands' vision serializer), so training does the same."""
        return [{**m, "content": [{"type": "text", "text": m["content"]}]} if isinstance(m.get("content"), str) else m
                for m in msgs]

    def prompt(self, msgs: list[dict], enc: Encoded | None, counts: list[int], generation: bool) -> str:
        p = self.processor()
        s = p.apply_chat_template(self.as_parts(msgs), tokenize=False, add_generation_prompt=generation)
        parts = s.split(p.image_token)
        assert len(parts) == len(counts) + 1, (len(parts) - 1, len(counts))
        out = [parts[0]]
        for i, rest in enumerate(parts[1:]):
            rows, cols = enc.layout[i]
            n = self._n_sub(rows, cols)
            assert counts[i] % n == 0, (counts[i], n)
            out.append(self.image_string(counts[i] // n, rows, cols) + rest)
        return "".join(out)

    def forward(self, model, ids: torch.Tensor, feats: torch.Tensor | None, n_tail: int) -> torch.Tensor:
        inner = model.model
        emb = inner.get_input_embeddings()(ids)
        if feats is not None:
            n_img = int((ids == self.image_token_id).sum())
            assert n_img == feats.shape[0], (n_img, feats.shape[0])
            emb = inner.inputs_merger(input_ids=ids, inputs_embeds=emb, image_hidden_states=feats)
        h = inner.text_model(inputs_embeds=emb, use_cache=False).last_hidden_state
        return model.lm_head(h[:, -n_tail:])


# ---------------------------------------------------------------------------------------------------------------------
# Kimi-VL-A3B-Instruct (2026-10-30; replaces Idefics3 in the reader panel and the attribution study)
# ---------------------------------------------------------------------------------------------------------------------
def _kimi_import_shims() -> None:
    """The checkpoint's remote modeling code (written for transformers 4.4x) imports names transformers 5.x dropped.
    Re-provide them before the dynamic module is imported; none of them is used on the paths this family runs."""
    import transformers.activations as act
    import transformers.pytorch_utils as pu
    import transformers.utils.import_utils as iu
    if not hasattr(act, "PytorchGELUTanh"):
        class PytorchGELUTanh(torch.nn.Module):
            def forward(self, x):
                return F.gelu(x, approximate="tanh")
        act.PytorchGELUTanh = PytorchGELUTanh
    if not hasattr(pu, "is_torch_greater_or_equal_than_1_13"):
        pu.is_torch_greater_or_equal_than_1_13 = True
    if not hasattr(iu, "is_torch_fx_available"):
        iu.is_torch_fx_available = lambda: True
    import transformers.utils as tu
    for name in ("add_start_docstrings", "add_start_docstrings_to_model_forward", "replace_return_docstrings"):
        if not hasattr(tu, name):
            setattr(tu, name, lambda *a, **k: (lambda f: f))
    if not hasattr(tu, "is_flash_attn_greater_or_equal_2_10"):
        tu.is_flash_attn_greater_or_equal_2_10 = lambda: False
    import transformers.modeling_attn_mask_utils as mu
    if not hasattr(mu, "_prepare_4d_causal_attention_mask"):
        mu._prepare_4d_causal_attention_mask = None


class KimiVLFamily:
    """Kimi-VL-A3B-Instruct: MoonViT (native resolution, 14 px patches, 2D RoPE, 27 blocks) -> 2 x 2 patch merge ->
    MLP projector -> Moonlight MoE decoder (DeepSeek-V3 architecture: MLA attention, 64 routed + 2 shared experts,
    6 active, 27 layers, 16B total / 3B active). An image is ONE token grid of (h/2) x (w/2) (no tiles), so the fixed
    pooling P_s averages that grid to ceil(h/2s) x ceil(w/2s), as for Qwen3-VL; the prompt keeps the template's
    <|media_start|>image<|media_content|> ... <|media_end|> wrapper with k <|media_pad|> tokens.

    The remote decoder only has eager / flash-attn attention (flash-attn is not installed; eager materialises a
    16 x L x L score matrix per layer) and its eval-mode MoE runs under torch.no_grad (no gradient back to the vision
    tower). `forward` therefore runs the decoder itself from the loaded modules' weights: MLA projections + RoPE as the
    remote code computes them, causal SDPA (v padded to the q/k head size so the flash kernel applies), the MoE with
    the remote gate (sigmoid scores, e_score_correction_bias top-6, normalised, x 2.446) and a gradient-carrying
    expert loop, per-layer activation checkpointing. `check_forward` (tests / first step) compares it to the remote
    eager forward on a short prompt."""
    name = "kimivl"
    n_vision_blocks = 27
    default_blocks = (23, 24, 25, 26)
    tool_mode = "text"
    image_token = "<|media_pad|>"

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.tok = self.ip = None
        self.image_token_id = None
        self._grid_cache: dict[tuple[int, int], tuple[int, int]] = {}
        self._mod = None

    # ---- model -------------------------------------------------------------------------------------------------
    def tokenizer(self):
        if self.tok is None:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            self.image_token_id = int(self.tok.convert_tokens_to_ids(self.image_token))
        return self.tok

    def image_processor(self):
        if self.ip is None:
            from transformers import AutoImageProcessor
            self.ip = AutoImageProcessor.from_pretrained(self.model_path, trust_remote_code=True)
        return self.ip

    def load(self, dtype=torch.bfloat16, device="cuda"):
        import sys
        from transformers import AutoModelForCausalLM
        _kimi_import_shims()
        self._patch_tie_weights()
        model = AutoModelForCausalLM.from_pretrained(self.model_path, config=self._config(), trust_remote_code=True,
                                                     dtype=dtype, attn_implementation="eager").to(device).eval()
        self._mod = sys.modules[type(model).__module__]
        self._reset_rope(model)
        for blk in model.vision_tower.encoder.blocks:    # one image per call -> a small block mask; sdpa, not eager
            blk.attn_implementation = "sdpa"
            # ~4.2K patches per screenshot: keep only each block's input (non-reentrant checkpoint, so the LoRA
            # parameters inside a block still get gradients although the block input needs none)
            blk._plain_forward = blk.forward
            blk.forward = self._ckpt_block(blk)
        model.config.use_cache = False
        self.tokenizer()
        assert int(model.config.media_placeholder_token_id) == self.image_token_id
        return model, self.tok

    @staticmethod
    def _ckpt_block(blk):
        from torch.utils.checkpoint import checkpoint

        def fwd(hidden_states, cu_seqlens, rope_freqs_cis=None):
            if torch.is_grad_enabled() and any(p.requires_grad for p in blk.parameters()):
                return checkpoint(blk._plain_forward, hidden_states, cu_seqlens, rope_freqs_cis, use_reentrant=False)
            return blk._plain_forward(hidden_states, cu_seqlens, rope_freqs_cis=rope_freqs_cis)
        return fwd

    def _patch_tie_weights(self) -> None:
        """transformers 5.x calls tie_weights(recompute_mapping=...); the remote override takes no arguments.
        Kimi-VL does not tie its embeddings (tie_word_embeddings false); forward the call to the decoder."""
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        cls = get_class_from_dynamic_module("modeling_kimi_vl.KimiVLForConditionalGeneration", self.model_path)
        if not getattr(cls, "_vagent_tie", False):
            cls.tie_weights = lambda self, *a, **k: self.language_model.tie_weights(*a, **k)
            cls._vagent_tie = True

    @staticmethod
    def _reset_rope(model) -> None:
        """The decoder's rotary tables are non-persistent buffers built in __init__; transformers 5.x builds the
        model on the meta device and materialises such buffers without re-running __init__. Recompute inv_freq
        from (base, dim) exactly as the remote __init__ does and drop the cos/sin cache (rebuilt on first use).
        The vision 2D RoPE is computed lazily on first use and needs nothing."""
        n = 0
        for layer in model.language_model.model.layers:
            r = layer.self_attn.rotary_emb
            dev = model.get_input_embeddings().weight.device
            inv = 1.0 / (r.base ** (torch.arange(0, r.dim, 2, dtype=torch.float32, device=dev) / r.dim))
            r.register_buffer("inv_freq", inv, persistent=False)
            r.max_seq_len_cached = None
            n += 1
        assert n == len(model.language_model.model.layers)

    def _config(self):
        """transformers 5.x standardises `rope_scaling` (None in config.json) into {"rope_type": "default", ...};
        the remote attention then reads rope_scaling["type"] and fails. Restore the checkpoint's own values:
        no scaling, rope_theta from config.json (800000)."""
        import json
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)
        raw = json.load(open(hf_hub_download(self.model_path, "config.json")))["text_config"]
        tc = cfg.text_config
        tc.rope_scaling = raw.get("rope_scaling")
        tc.rope_theta = raw["rope_theta"]
        return cfg

    def lora_regex(self, blocks) -> str:
        b = "|".join(str(i) for i in blocks)
        return rf".*vision_tower\.encoder\.blocks\.({b})\.(wqkv|wo|mlp\.fc0|mlp\.fc1)"

    def save_aux(self, out: str) -> None:
        copy_repo_files(self.model_path, out)       # tokenizer (tiktoken), processor, chat template, remote code

    # ---- images ------------------------------------------------------------------------------------------------
    def grid(self, width: int, height: int) -> tuple[int, int]:
        """(rows, cols) of the decoder-facing token grid (patch grid / 2) the processor gives this image size."""
        key = (int(width), int(height))
        if key not in self._grid_cache:
            from PIL import Image
            out = self.image_processor()(images=[Image.new("RGB", key, (0, 0, 0))], return_tensors="pt")
            gh, gw = (int(x) for x in out["image_grid_hws"][0])
            self._grid_cache[key] = (gh // 2, gw // 2)
        return self._grid_cache[key]

    @staticmethod
    def pooled_hw(rows: int, cols: int, scale: int) -> tuple[int, int]:
        return (rows, cols) if scale == 1 else (max(1, math.ceil(rows / scale)), max(1, math.ceil(cols / scale)))

    def level_tokens(self, width: int, height: int) -> dict[str, int]:
        r, c = self.grid(width, height)
        return {lvl: math.prod(self.pooled_hw(r, c, SCALE[lvl])) for lvl in VISUAL_LEVELS}

    def pixels(self, images: list) -> Encoded:
        out = self.image_processor()(images=_pil(images), return_tensors="pt")
        hws = [(int(h), int(w)) for h, w in out["image_grid_hws"]]
        return Encoded({"pixel_values": out["pixel_values"], "image_grid_hws": torch.as_tensor(out["image_grid_hws"])},
                       [1] * len(hws), [(h // 2, w // 2) for h, w in hws])

    def encode(self, model, enc: Encoded, device, dtype) -> list[tuple[torch.Tensor, int]]:
        """Per image ([rows * cols, d_llm], 1): MoonViT -> 2 x 2 merge -> projector, one image per tower call."""
        pv = enc.tensors["pixel_values"]
        hws = enc.tensors["image_grid_hws"]
        out, i = [], 0
        for k, (rows, cols) in enumerate(enc.layout):
            n_patch = int(hws[k][0]) * int(hws[k][1])
            x = pv[i:i + n_patch].to(device=device, dtype=dtype)
            merged = model.vision_tower(x, hws[k:k + 1].to(device))            # [[rows*cols, 4, 1152]]
            f = model.multi_modal_projector(merged)                             # [rows*cols, 2048]
            assert f.shape[0] == rows * cols, (f.shape, rows, cols)
            out.append((f, 1))
            i += n_patch
        assert i == pv.shape[0], (i, pv.shape)
        return out

    def pool(self, feats: torch.Tensor, n: int, level: str, layout: tuple[int, int] = None) -> torch.Tensor:
        """Average the image's (rows, cols) token grid (`layout`, from `pixels`) to ceil(rows/s) x ceil(cols/s)."""
        s = SCALE[level]
        if s == 1:
            return feats
        rows, cols = layout
        d = feats.shape[-1]
        x = feats.reshape(rows, cols, d).permute(2, 0, 1).unsqueeze(0)
        kh, kw = self.pooled_hw(rows, cols, s)
        x = F.adaptive_avg_pool2d(x.float(), (kh, kw)).to(feats.dtype)
        return x[0].permute(1, 2, 0).reshape(kh * kw, d)

    # ---- prompt and forward ---------------------------------------------------------------------------------------
    def prompt(self, msgs: list[dict], enc: Encoded | None, counts: list[int], generation: bool) -> str:
        tok = self.tokenizer()
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=generation)
        parts = s.split(self.image_token)
        assert len(parts) == len(counts) + 1, (len(parts) - 1, len(counts))
        out = [parts[0]]
        for k, rest in zip(counts, parts[1:]):
            out.append(self.image_token * int(k) + rest)
        return "".join(out)

    def _attn(self, a, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        b, L, _ = x.shape
        H, dn, dr, dv = a.num_heads, a.qk_nope_head_dim, a.qk_rope_head_dim, a.v_head_dim
        q = a.q_proj(x) if a.q_lora_rank is None else a.q_b_proj(a.q_a_layernorm(a.q_a_proj(x)))
        q = q.view(b, L, H, dn + dr).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [dn, dr], dim=-1)
        ckv, k_pe = torch.split(a.kv_a_proj_with_mqa(x), [a.kv_lora_rank, dr], dim=-1)
        k_pe = k_pe.view(b, L, 1, dr).transpose(1, 2)
        kv = a.kv_b_proj(a.kv_a_layernorm(ckv)).view(b, L, H, dn + dv).transpose(1, 2)
        k_nope, v = torch.split(kv, [dn, dv], dim=-1)
        cos, sin = a.rotary_emb(v, seq_len=L)
        q_pe, k_pe = self._mod.apply_rotary_pos_emb(q_pe, k_pe, cos, sin, pos)
        q = torch.cat([q_nope, q_pe], -1)
        k = torch.cat([k_nope, k_pe.expand(b, H, L, dr)], -1)
        if dv < dn + dr:
            v = F.pad(v, (0, dn + dr - dv))
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=a.softmax_scale)[..., :dv]
        return a.o_proj(o.transpose(1, 2).reshape(b, L, H * dv))

    @staticmethod
    def _moe(m, x: torch.Tensor) -> torch.Tensor:
        if not hasattr(m, "gate"):                     # dense MLP (first_k_dense_replace layers)
            return m(x)
        b, L, d = x.shape
        idx, w, _ = m.gate(x)                          # [b*L, k] experts, fp32 weights (scaled, normalised)
        flat = x.reshape(-1, d)
        y = torch.zeros(flat.shape, dtype=torch.float32, device=x.device)
        for e in torch.unique(idx).tolist():
            rows, slot = (idx == e).nonzero(as_tuple=True)
            y = y.index_add(0, rows, m.experts[e](flat[rows]).float() * w[rows, slot].unsqueeze(-1))
        y = y.to(x.dtype).view(b, L, d)
        if getattr(m, "shared_experts", None) is not None:
            y = y + m.shared_experts(x)
        return y

    def _layer(self, layer, h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        h = h + self._attn(layer.self_attn, layer.input_layernorm(h), pos)
        return h + self._moe(layer.mlp, layer.post_attention_layernorm(h))

    def embed(self, model, ids: torch.Tensor, feats: torch.Tensor | None) -> torch.Tensor:
        emb = model.get_input_embeddings()(ids)
        if feats is not None:
            mask = (ids == self.image_token_id).unsqueeze(-1)
            assert int(mask.sum()) == feats.shape[0], (int(mask.sum()), feats.shape[0])
            emb = emb.masked_scatter(mask, feats.to(emb.dtype))
        return emb

    def forward(self, model, ids: torch.Tensor, feats: torch.Tensor | None, n_tail: int) -> torch.Tensor:
        from torch.utils.checkpoint import checkpoint
        # the decoder is frozen: keep it in eval mode even when the trainer calls model.train() (for the vision LoRA's
        # dropout); the remote MoE gate (noaux_tc top-k) asserts `not self.training` (job 21431682 died on it)
        model.language_model.eval()
        inner = model.language_model.model
        h = self.embed(model, ids, feats)
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        for layer in inner.layers:
            if torch.is_grad_enabled():
                h = checkpoint(self._layer, layer, h, pos, use_reentrant=False)
            else:
                h = self._layer(layer, h, pos)
        h = inner.norm(h[:, -n_tail:])
        return model.language_model.lm_head(h)

    @torch.no_grad()
    def check_forward(self, model, ids: torch.Tensor, n_tail: int = 8) -> float:
        """Max |logit difference| between `forward` and the remote eager forward on the same ids (text only)."""
        ours = self.forward(model, ids, None, n_tail).float()
        ref = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[:, -n_tail:].float()
        return float((ours - ref).abs().max())
