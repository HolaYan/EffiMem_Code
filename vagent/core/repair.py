"""Lenient repair of tool-call syntax in agent replies (2026-10-31; user decision to fix the readers' interface for all
readers alike). Applied by the egress proxy to every agent reply before the agent framework parses it; the recorded
response stays the raw model output and the call row counts the repairs (`n_repaired`). Nothing changes a reply that
already follows the expected syntax, so Qwen runs are unaffected.

Native tool calls (vLLM parser output)
  GLM-4.6V sometimes closes a value with the wrong tag, so the parser returns one argument holding the rest of the
  call: {"action": "open_app</arg_key>\\n<arg_key>value</arg_key>\\n<arg_value>WPS"} -> {"action": "open_app",
  "value": "WPS"}.
Text tool mode (OpenHands in-context function calling: <function=f><parameter=p>v</parameter></function>)
  <parameter>p\\nv / <parameter>p>v   -> <parameter=p>v          (Kimi-VL)
  <p>v</p> for a declared parameter p -> <parameter=p>v</parameter> (Gemma 3)
  a parameter left open before the next parameter or the end -> closed; a missing </function> -> appended
"""
from __future__ import annotations

import json
import re

FUNC_RE = re.compile(r"---- BEGIN FUNCTION #\d+: (\S+) ----(.*?)---- END FUNCTION", re.S)
PARAM_RE = re.compile(r"^\s*\(\d+\) (\w+) \(", re.M)
LEAK_KV = re.compile(r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>(.*?)(?=</arg_value>|</arg_key>|<arg_key>|$)", re.S)


def declared_params(req: dict) -> dict[str, list[str]]:
    """{function: [parameter names]} from the in-context function description in the system prompt."""
    out = {}
    for m in req.get("messages") or []:
        if m.get("role") != "system":
            continue
        c = m.get("content")
        text = c if isinstance(c, str) else " ".join(p.get("text", "") for p in c or [] if isinstance(p, dict))
        for name, body in FUNC_RE.findall(text):
            out[name] = PARAM_RE.findall(body)
    return out


def _repair_args(args: dict) -> tuple[dict, int]:
    n = 0
    out = dict(args)
    for k, v in args.items():
        if isinstance(v, str) and ("</arg_key>" in v or "<arg_value>" in v):
            head = re.split(r"</arg_key>|</arg_value>|<arg_key>", v, maxsplit=1)[0].strip()
            out[k] = head
            for k2, v2 in LEAK_KV.findall(v):
                k2 = k2.strip()
                if k2 and k2 not in args:
                    out[k2] = v2.strip()
            n += 1
    return out, n


def repair_text_call(text: str, params: dict[str, list[str]]) -> tuple[str, int]:
    if "<function=" not in text:
        return text, 0
    orig = text
    text = re.sub(r"<parameter>\s*([A-Za-z_]\w*)\s*(?:>|\n)", r"<parameter=\1>", text)
    m = re.search(r"<function=([^>\s]+)>", text)
    fname = m.group(1) if m else None
    for p in params.get(fname, []):
        text = re.sub(rf"<{re.escape(p)}>(.*?)</{re.escape(p)}>", rf"<parameter={p}>\1</parameter>", text, flags=re.S)
    # close a parameter left open before the next parameter / the end of the call
    text = re.sub(r"(<parameter=[^>]+>(?:(?!</parameter>|<parameter=|</function>).)*?)(?=\s*<parameter=|\s*</function>)",
                  lambda mm: mm.group(1) if mm.group(1).rstrip().endswith("</parameter>") else mm.group(1).rstrip() + "\n</parameter>",
                  text, flags=re.S)
    if "</function>" not in text:
        last_open = text.rfind("<parameter=")
        if last_open >= 0 and "</parameter>" not in text[last_open:]:
            text = text.rstrip() + "\n</parameter>"
        text = text.rstrip() + "\n</function>"
    return text, int(text != orig)


def repair_response(resp: dict, req: dict) -> tuple[dict, int]:
    """(possibly repaired copy of an OpenAI chat response, number of repairs)."""
    try:
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
    except Exception:
        return resp, 0
    n = 0
    new_msg = dict(msg)
    tcs = msg.get("tool_calls") or []
    if tcs:
        new_tcs = []
        for t in tcs:
            fn = dict(t.get("function") or {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = None
            if isinstance(args, dict):
                fixed, k = _repair_args(args)
                if k:
                    fn["arguments"] = json.dumps(fixed, ensure_ascii=False)
                    n += k
            new_tcs.append({**t, "function": fn})
        new_msg["tool_calls"] = new_tcs
    content = msg.get("content")
    if isinstance(content, str) and "<function=" in content:
        fixed, k = repair_text_call(content, declared_params(req))
        if k:
            new_msg["content"] = fixed
            n += k
    if not n:
        return resp, 0
    return {**resp, "choices": [{**choice, "message": new_msg}] + list((resp.get("choices") or [])[1:])}, n
