"""Reference-output NLL under a (modified) prompt through vLLM prompt_logprobs (v8, 2026-10-26).

The scoring request appends the recorded assistant reply to the prompt and asks the server for the log-probability
of every prompt token (prompt_logprobs=0: the actual token only), with add_generation_prompt=False so the reply is
rendered as a complete assistant turn (…<|im_end|>). The reply's token count N comes from rendering the same
assistant turn with the model's chat template locally (Qwen template; `assistant_turn`) and tokenizing it with the
model's tokenizer. The NLL is minus the sum of the last N prompt logprobs. The response's prompt_token_ids are
checked against the locally tokenized turn (`tail_ok`), and a result whose reply tokens were served from the prefix
cache (vLLM computes prompt logprobs only for uncached positions) is rejected (`cache_hit`): the caller resets the
prefix cache and retries.
"""
from __future__ import annotations

import json
import math
import time

GEN_PROMPT = "<|im_start|>assistant\n"


def assistant_turn(reply: dict) -> str:
    """The Qwen chat template's rendering of an assistant message (content, then tool calls), without GEN_PROMPT."""
    content = reply.get("content") or ""
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    s = content
    for i, tc in enumerate(reply.get("tool_calls") or []):
        if (i == 0 and content) or i > 0:
            s += "\n"
        f = tc.get("function") or tc
        args = f.get("arguments")
        s += '<tool_call>\n{"name": "' + f["name"] + '", "arguments": ' + \
             (args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)) + '}\n</tool_call>'
    return s + "<|im_end|>\n"


def clean_reply(reply: dict) -> dict:
    """The recorded reply as an OpenAI assistant message the server accepts (no nulls, no extra fields)."""
    out = {"role": "assistant", "content": reply.get("content") or ""}
    if reply.get("tool_calls"):
        out["tool_calls"] = [{"id": tc.get("id") or f"call_{i}", "type": "function",
                              "function": {"name": tc["function"]["name"],
                                           "arguments": tc["function"]["arguments"]
                                           if isinstance(tc["function"]["arguments"], str)
                                           else json.dumps(tc["function"]["arguments"], ensure_ascii=False)}}
                             for i, tc in enumerate(reply["tool_calls"])]
    return out


class CharTokenizer:
    """Tests only: one token per character (both the scorer and a fake server can use it)."""

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": [ord(c) for c in text]}


def tokenizer_for(name: str):
    if name == "chars":
        return CharTokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


class NLLScorer:
    def __init__(self, base_url: str, model: str, tokenizer, timeout_s: float = 900.0):
        import httpx
        self.base_url, self.model, self.tok = base_url.rstrip("/"), model, tokenizer
        self.client = httpx.Client(timeout=timeout_s)
        self._gen_n = len(self._ids(GEN_PROMPT))

    def _ids(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def reply_ids(self, reply: dict) -> list[int]:
        """Token ids of the reference output (the assistant turn after GEN_PROMPT, incl. <|im_end|>\\n)."""
        return self._ids(GEN_PROMPT + assistant_turn(reply))[self._gen_n:]

    def body(self, messages: list[dict], tools: list | None, reply: dict) -> dict:
        b = {"model": self.model, "messages": list(messages) + [clean_reply(reply)], "max_tokens": 1,
             "temperature": 0.0, "prompt_logprobs": 0, "add_generation_prompt": False,
             "return_token_ids": True, "stream": False}
        if tools:
            b["tools"] = tools
        return b

    def score(self, messages: list[dict], tools: list | None, reply: dict) -> dict:
        ids = self.reply_ids(reply)
        n = len(ids)
        t0 = time.time()
        body = self.body(messages, tools, reply)
        r = None
        for attempt in range(4):   # 2026-10-30: a transient TCP reset killed a 3.5 h label job (server stayed healthy)
            try:
                r = self.client.post(self.base_url + "/v1/chat/completions", json=body)
                if r.status_code < 500:
                    break
                err = f"http {r.status_code}: {r.text[:300]}"
            except Exception as e:   # httpx transport errors: connection reset, read timeout
                r, err = None, repr(e)[:300]
            if attempt == 3:
                return {"ok": False, "error": err, "transport_error": r is None, "n_out": n, "latency_s": time.time() - t0}
            time.sleep(2.0 * (attempt + 1))
        lat = time.time() - t0
        if r.status_code != 200:
            return {"ok": False, "error": f"http {r.status_code}: {r.text[:300]}", "n_out": n, "latency_s": lat}
        d = r.json()
        plp = d.get("prompt_logprobs") or []
        usage = d.get("usage") or {}
        ptoks = usage.get("prompt_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        tail = plp[-n:] if n else []
        if len(tail) < n or any(x is None or not x for x in tail):
            return {"ok": False, "error": "missing prompt logprobs for the reply tokens", "n_out": n,
                    "prompt_tokens": ptoks, "cached_tokens": cached, "latency_s": lat}
        lp = [next(iter(x.values()))["logprob"] for x in tail]
        pids = d.get("prompt_token_ids")
        tail_ok = None if not pids else list(pids[-n:]) == ids
        cache_hit = ptoks is not None and cached > ptoks - n   # reply tokens were cached: logprobs not computed
        if cache_hit or any(v == 0.0 for v in lp[:-1]) and sum(lp) == 0.0:
            return {"ok": False, "error": "reply tokens served from the prefix cache", "cache_hit": True,
                    "n_out": n, "prompt_tokens": ptoks, "cached_tokens": cached, "latency_s": lat}
        nll = -sum(lp)
        return {"ok": True, "nll": nll, "nll_per_tok": nll / max(n, 1), "n_out": n, "tail_ok": tail_ok,
                "prompt_tokens": ptoks, "cached_tokens": cached, "latency_s": lat,
                "max_tok_nll": -min(lp) if lp else math.nan}

    def reset_prefix_cache(self) -> bool:
        try:
            return self.client.post(self.base_url + "/reset_prefix_cache").status_code == 200
        except Exception:
            return False
