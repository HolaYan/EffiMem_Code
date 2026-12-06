"""LLM calls made for evaluation (e.g. MMLongBench-Doc answer extraction). Recorded with
usage_id=eval_extractor and kept out of the agent's token accounting (docs/agent-runtime-architecture.md §5.2)."""
from __future__ import annotations

import os
import time
import uuid

import httpx


class Extractor:
    """mode=proxy: the run's own served model through the egress proxy (recorded automatically).
    mode=external: any OpenAI-compatible endpoint (e.g. gpt-4o as in the official eval); recorded here."""

    def __init__(self, cfg: dict, proxy=None, recorder=None):
        self.cfg = cfg or {}
        self.mode = self.cfg.get("mode", "proxy")
        self.proxy, self.recorder = proxy, recorder
        if self.mode == "external":
            self.base_url = self.cfg["base_url"].rstrip("/")
            self.model = self.cfg["model"]
            self.key = os.environ.get(self.cfg.get("api_key_env", "OPENAI_API_KEY"), "")
        else:
            self.base_url = proxy.url_for("eval_extractor", "eval_extractor")
            self.model = self.cfg.get("model", proxy.served_model)
            self.key = "EMPTY"

    def chat(self, messages: list[dict], max_tokens: int = 256) -> str:
        body = {"model": self.model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "top_p": 1}
        t0 = time.time()
        try:
            r = httpx.post(self.base_url + "/chat/completions", json=body, timeout=300,
                           headers={"Authorization": f"Bearer {self.key}"})
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"]["content"] or ""
        except Exception:
            data, text = None, "Failed"
        if self.mode == "external" and self.recorder is not None:
            u = (data or {}).get("usage") or {}
            self.recorder.record_call({"call_id": uuid.uuid4().hex[:16], "episode_id": "eval_extractor",
                                       "usage_id": "eval_extractor", "model": self.model, "t_start": t0,
                                       "latency_s": time.time() - t0, "prompt_tokens": u.get("prompt_tokens"),
                                       "completion_tokens": u.get("completion_tokens")})
        return text
