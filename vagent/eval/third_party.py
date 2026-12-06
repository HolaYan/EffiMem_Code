"""Access to pinned official code under third_party/ (fetched by scripts/fetch_third_party.sh).

We import the official prompt builders / parsers / scorers instead of re-implementing them, so
protocol alignment with the papers does not depend on our transcription.
"""
from __future__ import annotations

import importlib
import os
import sys
import types
from functools import lru_cache
from pathlib import Path

from vagent.config import REPO_ROOT

PINNED = {
    "AndroTMem": ("https://github.com/CVC2233/AndroTMem", "0c2da7002baa5b0ee71f80dd6fbd90e33071e259"),
    "MMLongBench-Doc": ("https://github.com/mayubo2333/MMLongBench-Doc", "d73f0dc0be7e0a2ff6a403d5fe65fcd96461f384"),
}


def third_party_dir(name: str) -> Path:
    env = os.environ.get(f"VAGENT_{name.upper().replace('-', '_')}_DIR")
    p = Path(env) if env else REPO_ROOT / "third_party" / name
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/fetch_third_party.sh (or set VAGENT_..._DIR)")
    return p


def _import_from(dir_: Path, module: str, stubs: tuple[str, ...] = ()):
    for s in stubs:  # heavy deps the helpers we use never touch
        if s not in sys.modules:
            try:
                importlib.import_module(s)
            except Exception:
                sys.modules[s] = types.ModuleType(s)
    sys.path.insert(0, str(dir_))
    try:
        return importlib.import_module(module)
    finally:
        sys.path.remove(str(dir_))


@lru_cache(None)
def androtmem():
    """Returns a namespace with the official prompts/utils/scorer/parsers of AndroTMem."""
    d = third_party_dir("AndroTMem") / "evaluation"
    prompts = _import_from(d, "prompts")
    utils = _import_from(d, "utils")
    scorer = _import_from(d, "evaluate_predictions")
    # backends/qwen.py imports torch/transformers/qwen_vl_utils at module level; we only use its
    # static parsing helpers, so make those imports succeed without a real model stack. Stub a
    # module that is absent entirely; for one that is present but lacks a symbol qwen.py pulls
    # (e.g. transformers >= 4.57 renamed Qwen2_5_VLForConditionalGeneration), add just that symbol.
    needed = {"transformers": ("Qwen2_5_VLForConditionalGeneration", "AutoProcessor"),
              "qwen_vl_utils": ("process_vision_info",)}
    for mod in ("torch", "transformers", "qwen_vl_utils"):
        try:
            m = sys.modules.get(mod) or importlib.import_module(mod)
        except Exception:
            m = types.ModuleType(mod)
            m.bfloat16 = m.float16 = m.float32 = None
            m.cuda = types.SimpleNamespace(is_available=lambda: False)
            sys.modules[mod] = m
        for attr in needed.get(mod, ()):
            if not hasattr(m, attr):
                setattr(m, attr, (lambda *a, **k: (None, None)) if attr == "process_vision_info" else object)
    qwen = _import_from(d, "backends.qwen")
    hf = qwen._HFModel.__new__(qwen._HFModel)  # no model load: only parsing helpers are used
    return types.SimpleNamespace(prompts=prompts, utils=utils, scorer=scorer, qwen=qwen, parser=hf)


def androtmem_parse(text: str, version: str = "v1") -> dict:
    """Official Qwen output parsing: strip <think>, last JSON block, json_repair, normalize."""
    import json_repair

    ns = androtmem()
    hf = ns.parser
    out = hf._extract_last_json(hf._strip_think(text or ""))
    try:
        obj = json_repair.loads(out)
        if isinstance(obj, list):
            obj = next((x for x in obj if isinstance(x, dict) and "action" in x), obj[0] if obj else {})
        if not isinstance(obj, dict):
            obj = {}
    except Exception:
        obj = {}
    obj = hf._normalize_action(obj)
    if version == "v3":
        obj = hf._normalize_milestones(obj)
    return obj


@lru_cache(None)
def mmlb():
    d = third_party_dir("MMLongBench-Doc")
    score = _import_from(d, "eval.eval_score")
    prompt = (d / "eval" / "prompt_for_answer_extraction.md").read_text()
    return types.SimpleNamespace(score=score, extractor_prompt=prompt)
