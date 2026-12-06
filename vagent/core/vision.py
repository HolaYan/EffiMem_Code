"""Image utilities shared by counters, action-space mapping and the mock server."""
from __future__ import annotations

import base64
import hashlib
import io
import math
from pathlib import Path
from urllib.parse import unquote, urlparse

from PIL import Image


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2.5-VL / Qwen3-VL resize rule (factor = patch_size * merge_size: 28 for 2.5-VL, 32 for 3-VL).

    Used by ApproxCounter, by the mock server and by the abs-pixel coordinate mapper. Exact
    counting on the server should use HFCounter (the model's own processor) instead.
    """
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def qwen_image_tokens(width: int, height: int, patch_size: int, merge_size: int,
                      min_pixels: int, max_pixels: int, special_tokens: int = 2) -> int:
    factor = patch_size * merge_size
    h, w = smart_resize(height, width, factor, min_pixels, max_pixels)
    return (h // factor) * (w // factor) + special_tokens  # + <|vision_start|>, <|vision_end|>


_HF_PROC: dict = {}          # model id -> (processor, tokenizer); one per process
_HF_IMG_TOK: dict = {}       # (model id, width, height) -> image tokens
_HF_LOCK = __import__("threading").Lock()


def hf_image_tokens(model: str, width: int, height: int, proc_kwargs: dict | None = None) -> int:
    """Image tokens the reader's OWN HF processor assigns to a width x height image (2026-10-28, v10).

    `qwen_image_tokens` is Qwen's smart_resize rule; other readers tile or resize differently (InternVL dynamic
    448 px tiles, Pixtral 16 px patches on a 1024 px longest edge, Idefics3 364 px tiles, GLM-4.xV 28 px factor), so
    the text ladder's budget accounting on those readers uses the processor instead: tokens = len(input_ids of a
    one-image prompt) - len(input_ids of the same prompt without the image). The processor is loaded once per model
    (offline, from HF_HOME) and the count is cached per (model, size); AndroTMem screenshots share one size, so this
    costs one processor call per distinct size. `proc_kwargs` must equal the serve `mm_processor_kwargs`.
    """
    key = (model, int(width), int(height))
    with _HF_LOCK:
        if key in _HF_IMG_TOK:
            return _HF_IMG_TOK[key]
        if model not in _HF_PROC:
            from transformers import AutoProcessor
            proc = AutoProcessor.from_pretrained(model, trust_remote_code=True, **(proc_kwargs or {}))
            tok = getattr(proc, "tokenizer", None)
            if tok is None:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
            _HF_PROC[model] = (proc, tok)
        proc, tok = _HF_PROC[model]
        img = Image.new("RGB", (int(width), int(height)), (255, 255, 255))
        with_img = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "x"}]}]
        no_img = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
        try:
            p_i = proc.apply_chat_template(with_img, add_generation_prompt=True, tokenize=False)
            p_t = proc.apply_chat_template(no_img, add_generation_prompt=True, tokenize=False)
        except Exception:  # processors without a chat template: the bare image placeholder
            p_i, p_t = "<image>x", "x"
        n_i = int(proc(text=[p_i], images=[img], return_tensors="pt")["input_ids"].shape[-1])
        n_t = len(tok(p_t, add_special_tokens=False)["input_ids"])
        _HF_IMG_TOK[key] = max(1, n_i - n_t)
        return _HF_IMG_TOK[key]


def internvl_grid(width: int, height: int, max_dynamic_patch: int = 6, min_dynamic_patch: int = 1,
                  image_size: int = 448) -> tuple[int, int]:
    """(cols, rows) of 448 px tiles InternVL's dynamic preprocessing picks for an image: the grid with min..max tiles
    whose aspect ratio is closest to the image's (ties: the larger grid when the image has enough pixels)."""
    ratios = sorted({(i, j) for n in range(min_dynamic_patch, max_dynamic_patch + 1)
                     for i in range(1, n + 1) for j in range(1, n + 1)
                     if min_dynamic_patch <= i * j <= max_dynamic_patch}, key=lambda x: x[0] * x[1])
    aspect = width / height
    best, best_diff, area = (1, 1), float("inf"), width * height
    for r in ratios:
        diff = abs(aspect - r[0] / r[1])
        if diff < best_diff:
            best_diff, best = diff, r
        elif diff == best_diff and area > 0.5 * image_size * image_size * r[0] * r[1]:
            best = r
    return best


def internvl_image_tokens(width: int, height: int, max_dynamic_patch: int = 6, min_dynamic_patch: int = 1,
                          image_size: int = 448, use_thumbnail: bool = True, tokens_per_tile: int = 256,
                          special_tokens: int = 2) -> int:
    """InternVL dynamic tiling as vLLM serves it (vllm/transformers_utils/processors/internvl.py): the closest
    (cols, rows) grid with min..max tiles of `image_size` px, plus one thumbnail tile when more than one tile is used;
    each tile is 256 tokens for 448 px / patch 14 / downsample 0.5. `special_tokens` = <img> </img>."""
    best = internvl_grid(width, height, max_dynamic_patch, min_dynamic_patch, image_size)
    blocks = best[0] * best[1]
    if use_thumbnail and blocks != 1:
        blocks += 1
    return blocks * tokens_per_tile + special_tokens


def pixtral_image_tokens(width: int, height: int, max_image_size: int = 1024, patch_size: int = 16,
                         spatial_merge_size: int = 1, special_tokens: int = 1) -> int:
    """Pixtral / Mistral image tokens as mistral_common counts them (tokens/tokenizers/image.py): the image is
    scaled so that its longest side is at most `max_image_size`, then one token per patch plus one [IMG_BREAK] per
    row (vLLM pixtral.py: ([IMG] * ncols + [IMG_BREAK]) * nrows); `special_tokens` = the closing [IMG_END]."""
    w, h = width, height
    ratio = max(h / max_image_size, w / max_image_size)
    if ratio > 1:
        w, h = max(round(w / ratio), 1), max(round(h / ratio), 1)
    f = patch_size * spatial_merge_size
    ncols, nrows = (w - 1) // f + 1, (h - 1) // f + 1
    return (ncols + 1) * nrows + special_tokens


def image_tokens_for(vision: dict, width: int, height: int) -> int:
    """Image tokens under a policy `vision` block. `counter: hf` (+ `model`, `proc_kwargs`) asks the reader's own
    processor; `counter: internvl` / `counter: pixtral` are the analytic tiling rules above (their keyword fields
    may be given in the block); anything else is the Qwen smart_resize rule with the block's patch_size / merge_size /
    min_pixels / max_pixels (the default, unchanged for every Qwen run)."""
    c = vision.get("counter")
    if c == "hf":
        return hf_image_tokens(vision["model"], width, height, vision.get("proc_kwargs"))
    if c == "internvl":
        return internvl_image_tokens(width, height, **{k: v for k, v in vision.items()
                                                       if k in ("max_dynamic_patch", "min_dynamic_patch", "image_size",
                                                                "use_thumbnail", "tokens_per_tile")})
    if c == "pixtral":
        return pixtral_image_tokens(width, height, **{k: v for k, v in vision.items()
                                                      if k in ("max_image_size", "patch_size", "spatial_merge_size")})
    return qwen_image_tokens(width, height, vision["patch_size"], vision["merge_size"],
                             vision["min_pixels"], vision["max_pixels"])


def file_url(path: str | Path) -> str:
    return Path(path).resolve().as_uri()


def load_image_from_url(url: str, timeout: float = 10.0) -> Image.Image:
    """Load an image referenced in an OpenAI-style request (file://, data:, http(s)://)."""
    if url.startswith("data:"):
        _, _, b64 = url.partition(",")
        return Image.open(io.BytesIO(base64.b64decode(b64)))
    parsed = urlparse(url)
    if parsed.scheme == "file":
        return Image.open(unquote(parsed.path))
    if parsed.scheme in ("http", "https"):
        import httpx
        r = httpx.get(url, timeout=timeout)
        r.raise_for_status()
        return Image.open(io.BytesIO(r.content))
    return Image.open(url)  # bare path


def url_path(url: str) -> str | None:
    """Local path for file:// URLs (used for ID-based matching)."""
    parsed = urlparse(url)
    if parsed.scheme == "file":
        return str(Path(unquote(parsed.path)).resolve())
    return None


def pixel_hash(img: Image.Image) -> str:
    """Hash of decoded pixels: invariant to PNG/base64 re-encoding, sensitive to resize/lossy."""
    rgb = img.convert("RGB")
    h = hashlib.sha1()
    h.update(f"{rgb.size}".encode())
    h.update(rgb.tobytes())
    return h.hexdigest()


def perceptual_hash(img: Image.Image):
    import imagehash
    return imagehash.phash(img.convert("RGB"))


def to_data_url(img: Image.Image, fmt: str = "PNG", **save_kw) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, **save_kw)
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()
