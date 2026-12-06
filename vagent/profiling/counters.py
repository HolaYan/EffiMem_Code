"""Token counters (docs/agent-runtime-architecture.md §6.2 "Token counters").

- HFCounter: the model's own HF processor/tokenizer + chat template. Use this for real runs;
  healthcheck verifies it against vLLM's prompt_tokens (< 1%).
- ApproxCounter: dependency-free stand-in with a Qwen-like chat template and Qwen smart_resize
  image rule. Used by tests and the mock server; NOT for paper numbers.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any

from PIL import Image

from vagent.core.vision import qwen_image_tokens

IMG_PLACEHOLDER = "\x00IMG\x00"


class TokenCounter(ABC):
    name = "base"
    includes_history_reasoning = False  # does the chat template render past reasoning_content?

    @abstractmethod
    def text(self, s: str) -> int: ...

    @abstractmethod
    def image(self, img: Image.Image) -> int:
        """Tokens one image occupies in the prompt, incl. vision start/end specials."""

    @abstractmethod
    def prompt_total(self, messages: list[dict], tools: list[dict] | None, image_tokens: list[int]) -> int:
        """Full prompt length as the server computes it (chat template applied, images expanded)."""

    def tools_tokens(self, tools: list[dict] | None) -> int:
        if not tools:
            return 0
        probe = [{"role": "user", "content": "x"}]
        return self.prompt_total(probe, tools, []) - self.prompt_total(probe, None, [])

    def describe(self) -> dict:
        return {"name": self.name}


def openai_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if p.get("type") == "text")


# ----------------------------------------------------------------------------------------------
# Approximate counter (tests / mock server)
# ----------------------------------------------------------------------------------------------
_SPECIAL = re.compile(r"<\|[^|]+\|>")
_WORD = re.compile(r"\w+|[^\w\s]")


def approx_text_tokens(s: str) -> int:
    n = len(_SPECIAL.findall(s))
    return n + len(_WORD.findall(_SPECIAL.sub(" ", s)))


def qwen_like_render(messages: list[dict], tools: list[dict] | None, add_generation_prompt: bool = True,
                     render_history_reasoning: bool = False) -> str:
    """A Qwen2.5/3-style chat template. Images become IMG_PLACEHOLDER (expanded by the caller)."""
    out: list[str] = []
    msgs = list(messages)
    sys_text = None
    if msgs and msgs[0]["role"] == "system":
        sys_text = _render_content(msgs[0].get("content"))
        msgs = msgs[1:]
    if tools:
        head = (sys_text + "\n\n") if sys_text else ""
        tool_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        sys_text = (head + "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
                    + tool_lines + "\n</tools>\n\nFor each function call, return a json object with function "
                    "name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n"
                    '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>')
    if sys_text is not None:
        out.append(f"<|im_start|>system\n{sys_text}<|im_end|>\n")
    for m in msgs:
        role = m["role"]
        if role == "tool":
            out.append(f"<|im_start|>user\n<tool_response>\n{_render_content(m.get('content'))}\n</tool_response><|im_end|>\n")
            continue
        body = _render_content(m.get("content"))
        if role == "assistant":
            if render_history_reasoning and m.get("reasoning_content"):
                body = f"<think>\n{m['reasoning_content']}\n</think>\n\n" + body
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                args = fn.get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass
                body += "\n<tool_call>\n" + json.dumps({"name": fn.get("name"), "arguments": args},
                                                       ensure_ascii=False) + "\n</tool_call>"
        out.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
    return "".join(out)


def _render_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for p in content:
        if p.get("type") == "text":
            parts.append(p.get("text", ""))
        elif p.get("type") in ("image_url", "image", "image_embeds"):   # image_embeds: precomputed (TRACE)
            parts.append(IMG_PLACEHOLDER)
    return "".join(parts)


class ApproxCounter(TokenCounter):
    name = "approx"

    def __init__(self, patch_size: int = 16, merge_size: int = 2, min_pixels: int = 4 * 32 * 32,
                 max_pixels: int = 1003520, **_):
        self.patch_size, self.merge_size = patch_size, merge_size
        self.min_pixels, self.max_pixels = min_pixels, max_pixels

    def text(self, s: str) -> int:
        return approx_text_tokens(s)

    def image(self, img: Image.Image) -> int:
        w, h = img.size
        return qwen_image_tokens(w, h, self.patch_size, self.merge_size, self.min_pixels, self.max_pixels)

    def prompt_total(self, messages, tools, image_tokens) -> int:
        rendered = qwen_like_render(messages, tools, render_history_reasoning=self.includes_history_reasoning)
        pieces = rendered.split(IMG_PLACEHOLDER)
        if len(pieces) - 1 != len(image_tokens):
            raise ValueError(f"image count mismatch: template has {len(pieces) - 1}, got {len(image_tokens)}")
        return sum(approx_text_tokens(p) for p in pieces) + sum(image_tokens)

    def describe(self):
        return {"name": self.name, "patch_size": self.patch_size, "merge_size": self.merge_size,
                "min_pixels": self.min_pixels, "max_pixels": self.max_pixels}


# ----------------------------------------------------------------------------------------------
# Exact counter (server)
# ----------------------------------------------------------------------------------------------
class HFCounter(TokenCounter):
    """Uses the model's HF processor. min/max_pixels MUST equal the vLLM --mm-processor-kwargs."""

    name = "hf"

    def __init__(self, model_path: str, min_pixels: int | None = None, max_pixels: int | None = None,
                 image_spec: dict | None = None, **_):
        """2026-10-30, other readers: the processor loads with trust_remote_code (Kimi-VL); a checkpoint whose
        processor does not load under this transformers (InternVL3.5: its remote tokenizer lacks the native
        processor's special-token attributes) falls back to its tokenizer for text and template. Images: the Qwen
        grid rule when the image processor returns `image_grid_thw` (unchanged for Qwen runs), else `image_spec`
        (serve yaml `image_counter`, e.g. the InternVL tiling rule), else the processor's own count
        (`vagent.core.vision.hf_image_tokens`: expanded one-image prompt minus the text-only prompt)."""
        from transformers import AutoProcessor, AutoTokenizer  # optional dependency

        kw = {}
        if min_pixels:
            kw["min_pixels"] = min_pixels
        if max_pixels:
            kw["max_pixels"] = max_pixels
        self.model_path = model_path
        try:
            self.proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, **kw)
        except Exception:
            self.proc = None
        tok = getattr(self.proc, "tokenizer", None)
        self.tok = tok if tok is not None else AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        ip = getattr(self.proc, "image_processor", None)
        self.merge_size = getattr(ip, "merge_size", 2)
        self.image_spec = image_spec
        self.qwen_grid = False
        if image_spec is None and ip is not None:
            try:
                self.qwen_grid = "image_grid_thw" in ip(images=[Image.new("RGB", (64, 64))], return_tensors="np")
            except Exception:
                self.qwen_grid = False
        self.min_pixels, self.max_pixels = min_pixels, max_pixels
        # tokens a single image placeholder occupies in the *rendered* template string
        with_img = self._render([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "x"}]}], None)
        no_img = self._render([{"role": "user", "content": [{"type": "text", "text": "x"}]}], None)
        self._placeholder_len = self._n(with_img) - self._n(no_img)
        # does the template keep past reasoning_content?
        probe = [{"role": "user", "content": "q"},
                 {"role": "assistant", "content": "a", "reasoning_content": "ZZREASONZZ"},
                 {"role": "user", "content": "q2"}]
        try:
            self.includes_history_reasoning = "ZZREASONZZ" in self._render(probe, None)
        except Exception:
            self.includes_history_reasoning = False

    def _n(self, s: str) -> int:
        return len(self.tok.encode(s, add_special_tokens=False))

    def _render(self, hf_messages, tools) -> str:
        src = self.proc if (self.proc is not None and getattr(self.proc, "chat_template", None)) else self.tok
        kw = {"tools": tools} if tools else {}
        return src.apply_chat_template(hf_messages, add_generation_prompt=True, tokenize=False, **kw)

    @staticmethod
    def _merge_roles(msgs: list[dict]) -> list[dict]:
        """Adjacent same-role non-system messages as one, as the proxy sends them to strict-alternation templates
        (Gemma 3)."""
        out: list[dict] = []
        for m in msgs:
            if (out and m["role"] == out[-1]["role"] and m["role"] != "system"
                    and not m.get("tool_calls") and not out[-1].get("tool_calls")):
                a, b = out[-1]["content"], m["content"]
                a = a if isinstance(a, list) else [{"type": "text", "text": a or ""}]
                b = b if isinstance(b, list) else [{"type": "text", "text": b or ""}]
                out[-1] = {**out[-1], "content": a + b}
            else:
                out.append(dict(m))
        return out

    @staticmethod
    def _to_hf(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            mm = {k: v for k, v in m.items() if k in ("role", "tool_call_id", "name", "reasoning_content")}
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if p.get("type") == "text":
                        parts.append({"type": "text", "text": p.get("text", "")})
                    elif p.get("type") in ("image_url", "image"):
                        parts.append({"type": "image"})
                mm["content"] = parts
            else:
                mm["content"] = c or ""
            if m.get("tool_calls"):
                tcs = []
                for tc in m["tool_calls"]:
                    fn = dict(tc.get("function", {}))
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except Exception:
                            pass
                    tcs.append({"type": "function", "function": fn, "id": tc.get("id")})
                mm["tool_calls"] = tcs
            out.append(mm)
        return out

    @lru_cache(maxsize=4096)
    def _text_cached(self, s: str) -> int:
        return self._n(s)

    def text(self, s: str) -> int:
        return self._text_cached(s)

    def image(self, img: Image.Image) -> int:
        import numpy as np
        if self.qwen_grid:
            out = self.proc.image_processor(images=[img.convert("RGB")], return_tensors="np")
            grid = out["image_grid_thw"][0]
            return int(np.prod(grid)) // (self.merge_size ** 2) + 2
        from vagent.core.vision import hf_image_tokens, image_tokens_for
        w, h = img.size
        if self.image_spec:
            return int(image_tokens_for(self.image_spec, w, h))
        return int(hf_image_tokens(self.model_path, w, h))

    def prompt_total(self, messages, tools, image_tokens) -> int:
        hf = self._to_hf(messages)
        try:
            s = self._render(hf, tools)
        except Exception:
            s = self._render(self._merge_roles(hf), tools)
        n = self._n(s)
        return n - len(image_tokens) * self._placeholder_len + sum(image_tokens)

    def describe(self):
        return {"name": self.name, "model_path": self.model_path, "qwen_grid": self.qwen_grid,
                "image_spec": self.image_spec, "min_pixels": self.min_pixels,
                "max_pixels": self.max_pixels, "placeholder_len": self._placeholder_len,
                "includes_history_reasoning": self.includes_history_reasoning}


def build_counter(cfg: dict, serve_cfg: dict) -> TokenCounter:
    """counter.type: hf | approx. Pixel limits default to the serve config (they must match)."""
    mm = (serve_cfg.get("mm_processor_kwargs") or {})
    vis = serve_cfg.get("vision") or {}
    kind = cfg.get("type", "hf")
    min_px = cfg.get("min_pixels", mm.get("min_pixels"))
    max_px = cfg.get("max_pixels", mm.get("max_pixels"))
    if kind == "hf":
        return HFCounter(cfg.get("model_path") or serve_cfg["model"], min_pixels=min_px, max_pixels=max_px,
                         image_spec=cfg.get("image_spec", serve_cfg.get("image_counter")))
    if kind == "approx":
        kw = {"patch_size": vis.get("patch_size", 16), "merge_size": vis.get("merge_size", 2)}
        if min_px:
            kw["min_pixels"] = min_px
        if max_px:
            kw["max_pixels"] = max_px
        return ApproxCounter(**kw)
    raise ValueError(f"unknown counter type {kind}")
