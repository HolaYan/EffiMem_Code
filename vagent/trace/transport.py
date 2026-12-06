"""Getting k kept TRACE rows to the vLLM server, and counting them right.

A retired frame is represented in the harness by a MARKER image: a small PNG (a resized copy of the
original, so saved requests stay readable) whose size is exactly `32 * cols` x `32 * rows` pixels with
rows * cols = k. The ledger, the policy's budget and the mock server therefore count it as exactly k merged
tokens (+ the vision start/end specials), like any image. Right before a request leaves the egress proxy,
every marker part is replaced by an `image_embeds` part carrying the k kept rows (base + 3 DeepStack levels,
[k, 4 x 4096] bf16) and the matching grid (1, 2 * rows, 2 * cols). Format = the one G1 verified on vLLM
0.30 with --enable-mm-embeds: torch.save'd tensors, base64; grid as a 1-D [t, h, w] tensor.

Positions: vLLM derives M-RoPE positions from that grid, so on the server the k rows sit on a compact
rows x cols grid (filled in raster order of their original positions), not at their original positions as
in the paper. vagent/trace/reader.py runs both on the HF model to measure the difference
(experiments/trace_position_check.py).

Transport (v12, 2026-11-08): an unpooled screenshot as embeds is ~31 MB ([968, 16384] bf16), 42 MB in base64, and a
full-history prompt holds dozens of them: the JSON round trip, not the GPU, set the pace of the first pooled label
jobs (170 s a forward at 20+ embeds parts vs 18 s raw; the cluster killed the idle GPUs). With VAGENT_EMBEDS_DIR set
(scripts/slurm_*.sbatch: the job's node-local $TMPDIR; client and server always share the node) `embeds_part` writes
the tensor there once and sends `"image_embeds": "file://<path>"`; the server side is a small patch of vLLM's
MediaConnector.fetch_image_embedding (scripts/patch_vllm_embeds_file.py). The grid stays inline (base64), so
`embeds_tokens` and the mock server read it as before.
"""
from __future__ import annotations

import base64
import io
import math
import os
import uuid
from pathlib import Path

TOKEN_PX = 32       # patch 16 x spatial merge 2
MIN_K = 4           # k * 32 * 32 must reach min_pixels = 3136 or the processor would upscale the marker


def factor_grid(k: int) -> tuple[int, int]:
    """(rows, cols) with rows * cols = k, rows >= cols, cols the largest divisor <= sqrt(k)."""
    k = int(k)
    if k < MIN_K:
        raise ValueError(f"TRACE marker needs k >= {MIN_K}, got {k}")
    cols = max(d for d in range(1, int(math.isqrt(k)) + 1) if k % d == 0)
    rows = k // cols
    if rows / cols > 200:   # Qwen smart_resize refuses aspect ratios above 200
        raise ValueError(f"k={k} only factors as {rows} x {cols} (aspect > 200); use another budget")
    return rows, cols


def grid_thw(k: int, merge: int = 2) -> tuple[int, int, int]:
    rows, cols = factor_grid(k)
    return 1, merge * rows, merge * cols


def write_marker(src_image: str | Path, k: int, dst: str | Path) -> tuple[int, int, int]:
    """Write the k-token marker PNG for `src_image`; returns its grid (t, h, w)."""
    from PIL import Image
    rows, cols = factor_grid(k)
    with Image.open(src_image) as im:
        im.convert("RGB").resize((cols * TOKEN_PX, rows * TOKEN_PX), Image.LANCZOS).save(dst)
    return grid_thw(k)


def tensor_b64(t) -> str:
    import torch
    buf = io.BytesIO()
    torch.save(t.contiguous().cpu(), buf)
    return base64.b64encode(buf.getvalue()).decode()


def b64_tensor(s: str):
    import torch
    return torch.load(io.BytesIO(base64.b64decode(s)), weights_only=True)


def embeds_dir() -> Path | None:
    """Where file-referenced embeds go (env VAGENT_EMBEDS_DIR; unset = inline base64)."""
    d = os.environ.get("VAGENT_EMBEDS_DIR")
    return Path(d) if d else None


def embeds_part(feats, grid: tuple[int, int, int]) -> dict:
    """OpenAI-style content part for vLLM: feats [k, 4 * d] (base + DeepStack), grid (1, 2r, 2c). The tensor goes
    inline (base64) or, with VAGENT_EMBEDS_DIR, into a file referenced by `file://` (see the module docstring)."""
    import torch
    t, h, w = grid
    k = t * h * w // 4
    if feats.shape[0] != k:
        raise ValueError(f"TRACE embeds: {feats.shape[0]} rows for grid {grid} ({k} tokens)")
    feats = feats.to(torch.bfloat16).contiguous().cpu()
    d = embeds_dir()
    if d is None:
        data = tensor_b64(feats)
    else:
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{uuid.uuid4().hex}.pt"
        tmp = f.with_suffix(".tmp")
        torch.save(feats, tmp)
        tmp.replace(f)
        data = f"file://{f}"
    return {"type": "image_embeds",
            "image_embeds": {"image_embeds": data,
                             "image_grid_thw": tensor_b64(torch.tensor([t, h, w], dtype=torch.long))}}


def embeds_file(part: dict) -> Path | None:
    """The file an `image_embeds` part references (None when inline)."""
    v = part.get("image_embeds", {}).get("image_embeds") if part.get("type") == "image_embeds" else None
    return Path(v[len("file://"):]) if isinstance(v, str) and v.startswith("file://") else None


def embeds_tensor(part: dict):
    """The tensor of an `image_embeds` part (inline or file)."""
    import torch
    f = embeds_file(part)
    return torch.load(f, weights_only=True) if f else b64_tensor(part["image_embeds"]["image_embeds"])


def drop_embeds_part(part: dict, delay_s: float = 0.0) -> None:
    """Remove the file of a file-referenced part once its cache entry is gone. `delay_s` > 0 defers the unlink (a
    daemon timer): a request that fetched the part from the cache just before the eviction still has to be served."""
    f = embeds_file(part)
    if f is None:
        return

    def _unlink():
        try:
            f.unlink()
        except FileNotFoundError:
            pass

    if delay_s > 0:
        import threading
        t = threading.Timer(delay_s, _unlink)
        t.daemon = True
        t.start()
    else:
        _unlink()


def embeds_tokens(part: dict, merge: int = 2) -> int:
    """Merged tokens an `image_embeds` part occupies (from its grid)."""
    g = b64_tensor(part["image_embeds"]["image_grid_thw"]).flatten().tolist()
    return int(g[0] * g[1] * g[2]) // (merge * merge)
