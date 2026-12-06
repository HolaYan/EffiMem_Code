"""KV-cache size per token, from the model's config.json (no transformers import needed).

bytes/token = 2 (K and V) x n_attention_layers x num_key_value_heads x head_dim x bytes_per_element

Only layers that keep a growing KV cache are counted: for hybrid models whose config lists
`layer_types`, linear-attention / sliding-window layers are excluded (their cache does not grow
with context length, so they are not part of the per-token cost). For multimodal configs the
language model's `text_config` is used: image tokens are ordinary sequence positions there.
"""
from __future__ import annotations

import json
from pathlib import Path

_DTYPE_BYTES = {"float32": 4, "fp32": 4, "float16": 2, "fp16": 2, "half": 2, "bfloat16": 2, "bf16": 2}
_FULL_ATTENTION = {"full_attention", "attention", "global", "full"}


def load_model_config(model_path: str) -> dict:
    """config.json from a local model dir, else from the HF cache / Hub via huggingface_hub."""
    p = Path(model_path)
    if (p / "config.json").exists():
        return json.loads((p / "config.json").read_text())
    if model_path.count("/") != 1:
        raise FileNotFoundError(f"no config.json for {model_path!r} (not a local dir or a Hub repo id)")
    from huggingface_hub import hf_hub_download  # installed alongside transformers
    return json.loads(Path(hf_hub_download(model_path, "config.json")).read_text())


def _elem_bytes(cache_dtype: str | None, model_dtype: str | None) -> int | None:
    cd = (cache_dtype or "auto").lower()
    if cd.startswith("fp8") or cd.startswith("int8"):
        return 1
    if cd != "auto":
        return _DTYPE_BYTES.get(cd)
    return _DTYPE_BYTES.get(str(model_dtype or "bfloat16").lower().replace("torch.", ""))


def kv_bytes_per_token(config: dict, cache_dtype: str | None = "auto") -> dict:
    """Per-token KV footprint for a model config dict. Returns the inputs used, so a manifest
    reader can check them; `kv_bytes_per_token` is None if a field is missing."""
    t = config.get("text_config") or config.get("llm_config") or config
    n_layers = t.get("num_hidden_layers")
    layer_types = t.get("layer_types")
    if layer_types:
        n_layers = sum(1 for lt in layer_types if str(lt).lower() in _FULL_ATTENTION)
    n_heads = t.get("num_attention_heads")
    n_kv = t.get("num_key_value_heads") or n_heads
    head_dim = t.get("head_dim") or (t["hidden_size"] // n_heads if t.get("hidden_size") and n_heads else None)
    model_dtype = t.get("torch_dtype") or t.get("dtype") or config.get("torch_dtype") or config.get("dtype")
    eb = _elem_bytes(cache_dtype, model_dtype)
    ok = all(v is not None for v in (n_layers, n_kv, head_dim, eb))
    return {"n_kv_layers": n_layers, "num_key_value_heads": n_kv, "head_dim": head_dim,
            "bytes_per_element": eb, "cache_dtype": cache_dtype or "auto", "model_dtype": model_dtype,
            "kv_bytes_per_token": 2 * n_layers * n_kv * head_dim * eb if ok else None}


def kv_model_info(model_path: str, cache_dtype: str | None = "auto") -> dict:
    try:
        return {"model_path": model_path, **kv_bytes_per_token(load_model_config(model_path), cache_dtype)}
    except Exception as e:  # never fail a run over a manifest field
        return {"model_path": model_path, "error": repr(e)[:200], "kv_bytes_per_token": None}
