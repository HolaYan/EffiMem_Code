"""A mock vLLM OpenAI-compatible server for CPU-only end-to-end tests and dry runs.

It mimics what matters for the harness: prompt_tokens computed from the chat template with image
expansion (ApproxCounter rules), prefix caching (cached_tokens), context-length errors, /metrics,
and a scripted "model" that drives each env through its tools.

    python -m tests.mock_vllm --port 8001
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

from vagent.core.vision import load_image_from_url
from vagent.profiling.counters import ApproxCounter, approx_text_tokens, qwen_like_render, IMG_PLACEHOLDER

BLOCK = 16


def _images_in(messages):
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if p.get("type") == "image_url":
                    out.append(p["image_url"]["url"])
    return out


def _image_parts(messages):
    """Image-bearing parts in prompt order: image_url, or image_embeds (precomputed rows, as vLLM's
    --enable-mm-embeds takes them; TRACE). Like vLLM, an image_embeds part costs its grid's tokens."""
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if p.get("type") in ("image_url", "image_embeds"):
                    yield p


class MockState:
    def __init__(self, max_model_len: int, counter: ApproxCounter, token_noise: int = 0):
        self.max_model_len, self.counter, self.token_noise = max_model_len, counter, token_noise
        self.lock = threading.Lock()
        self.seen: dict[str, int] = {}  # prefix-chain hash -> tokens up to that point
        self.m = {"prompt_tokens_total": 0, "generation_tokens_total": 0, "prefix_queries": 0,
                  "prefix_hits": 0, "requests": 0}
        self.requests: list[dict] = []
        self.n_embeds = 0   # image_embeds parts received

    def count(self, body: dict) -> tuple[int, int]:
        msgs, tools = body["messages"], body.get("tools")
        img_tokens = []
        kinds = {p["type"] for p in _image_parts(msgs)}
        if kinds == {"image_url", "image_embeds"}:   # vLLM chat_utils._resolve_items: all raw or all embeds
            raise ValueError("Mixing raw image and embedding inputs is not allowed (parameter=image_embeds)")
        for p in _image_parts(msgs):
            if p["type"] == "image_url":
                img_tokens.append(self.counter.image(load_image_from_url(p["image_url"]["url"])))
            else:
                from vagent.trace.transport import embeds_tokens
                img_tokens.append(embeds_tokens(p) + 2)   # + <|vision_start|>, <|vision_end|>
                self.n_embeds += 1
        total = self.counter.prompt_total(msgs, tools, img_tokens) + self.token_noise
        # prefix cache: chain over (tools, message_i)
        h = hashlib.sha1(json.dumps(tools or [], sort_keys=True).encode())
        chain, cum, cached = [], 0, 0
        it = iter(img_tokens)
        for i, m in enumerate(msgs):
            h.update(json.dumps(m, sort_keys=True).encode())
            rendered = qwen_like_render([m] if i else [m], tools if i == 0 else None, add_generation_prompt=False)
            pieces = rendered.split(IMG_PLACEHOLDER)
            cum += sum(approx_text_tokens(p) for p in pieces) + sum(next(it, 0) for _ in range(len(pieces) - 1))
            key = h.hexdigest()
            chain.append((key, cum))
        with self.lock:
            for key, c in chain:
                if key in self.seen:
                    cached = min(c, total)
            for key, c in chain:
                self.seen[key] = c
        cached = (cached // BLOCK) * BLOCK
        return total, cached


def scripted_reply(body: dict) -> dict:
    """The fake model. Returns an OpenAI `message` dict."""
    msgs = body["messages"]
    tools = {t["function"]["name"] for t in body.get("tools") or []}
    n_asst = sum(1 for m in msgs if m["role"] == "assistant")
    sys_text = msgs[0]["content"] if msgs and isinstance(msgs[0].get("content"), str) else \
        "".join(p.get("text", "") for p in (msgs[0].get("content") or []) if isinstance(p, dict)) if msgs else ""
    model = body.get("model", "")

    recorded = {t["function"]["name"] for t in body.get("tools") or []
                if "progress" in t["function"].get("parameters", {}).get("properties", {})}

    def call(name, args):
        if name in recorded:   # run option progress_record: the agent's running task record
            args = {**args, "progress": f"mock record {n_asst}"}
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{n_asst}_{int(time.time()*1e6)%10**8}", "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]}

    if "textonly" in model:   # never calls a tool, not even under a named tool_choice (sources that never finish)
        return {"role": "assistant", "content": "I think the answer is 42."}
    tc = body.get("tool_choice")
    if isinstance(tc, dict) and tc.get("type") == "function":   # named tool_choice: vLLM constrains the call
        return call(tc["function"]["name"], {"answer": "forced"})
    if "get_weather" in tools:  # healthcheck
        return call("get_weather", {"city": "Paris"})
    if "view" in tools:  # canary env
        return call("view", {"page": 1}) if n_asst == 0 else call("finish", {"answer": "B"})
    if "recall" in tools and "recall" in model:
        # mock-recall: recall the oldest omitted observation once, right after it is first omitted
        last = msgs[-1] if msgs else {}
        last_text = last.get("content") if isinstance(last.get("content"), str) else \
            "".join(p.get("text", "") for p in (last.get("content") or []) if isinstance(p, dict))
        if "[recalled screenshot" not in last_text:
            import re
            ids = []
            for m in msgs:
                c = m.get("content")
                txt = c if isinstance(c, str) else "".join(p.get("text", "") for p in (c or []) if isinstance(p, dict))
                ids += [int(x) for x in re.findall(r"\(id=(\d+)\)", txt)]
            n_recalled = sum(1 for m in msgs for tc in (m.get("tool_calls") or [])
                             if tc.get("function", {}).get("name") == "recall")
            if ids and n_recalled == 0:
                return call("recall", {"id": min(ids)})
    if "act" in tools:
        return call("act", {"action": "tap", "x": 500, "y": 500})
    if "view_pages" in tools:
        last = msgs[-1] if msgs else {}
        last_text = last.get("content") if isinstance(last.get("content"), str) else \
            "".join(p.get("text", "") for p in (last.get("content") or []) if isinstance(p, dict))
        if "reached the step limit" in last_text and "stubborn" not in model:   # DocEnv.final_answer_prompt
            return call("finish", {"answer": "forced"})
        seq = [("get_doc_info", {})]
        if "search_text" in tools:
            seq.append(("search_text", {"query": "revenue growth"}))
        seq += [("view_pages", {"pages": [1, 2]})]
        if "crop_region" in tools:
            seq.append(("crop_region", {"page": 1, "bbox": [0, 0, 500, 500]}))
        seq += [("view_pages", {"pages": [1]}), ("finish", {"answer": "42"})]
        name, args = seq[min(n_asst, len(seq) - 1)]
        return call(name, args)
    if "Mobile GUI Assistant" in sys_text:
        out = {"action": {"action": "tap", "x": 500, "y": 500, "value": "",
                          "x_end": 0, "y_end": 0, "direction": "", "distance": ""}}
        if "Milestone Anchors" in sys_text:  # official v3: also emit one anchor per step, numbered by how
            # many anchors the context already carries, so tests can check accumulation
            user = " ".join(p.get("text", "") for m in msgs if m.get("role") == "user"
                            for p in (m["content"] if isinstance(m["content"], list) else [{"text": m["content"]}]))
            k = user.count("[context_info] mock anchor")
            out["milestones"] = [{"content_en": f"[context_info] mock anchor {k}",
                                  "description_en": f"needed after step {k}"}]
        return {"role": "assistant", "content": json.dumps(out)}
    return {"role": "assistant", "content": "The answer is 42."}


def create_app(max_model_len: int = 65536, token_noise: int = 0, patch_size: int = 16, merge_size: int = 2,
               max_pixels: int = 1003520, min_pixels: int = 4 * 32 * 32) -> FastAPI:
    st = MockState(max_model_len, ApproxCounter(patch_size, merge_size, min_pixels, max_pixels), token_noise)
    app = FastAPI()
    app.state.mock = st

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        st.requests.append(body)
        try:
            total, cached = st.count(body)
        except Exception as e:
            return JSONResponse({"error": {"message": f"bad request: {e!r}", "type": "BadRequestError"}}, status_code=400)
        if total > st.max_model_len:
            return JSONResponse({"object": "error", "message":
                                 f"This model's maximum context length is {st.max_model_len} tokens. However, you requested {total} tokens.",
                                 "type": "BadRequestError", "code": 400}, status_code=400)
        msg = scripted_reply(body)
        comp = approx_text_tokens(msg.get("content") or json.dumps(msg.get("tool_calls")))
        with st.lock:
            st.m["requests"] += 1
            st.m["prompt_tokens_total"] += total
            st.m["generation_tokens_total"] += comp
            st.m["prefix_queries"] += total
            st.m["prefix_hits"] += cached
        return {"id": "mock", "object": "chat.completion", "created": int(time.time()), "model": body.get("model"),
                "choices": [{"index": 0, "message": msg,
                             "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": total, "completion_tokens": comp, "total_tokens": total + comp,
                          "prompt_tokens_details": {"cached_tokens": cached}}}

    @app.get("/metrics")
    async def metrics():
        m = st.m
        return PlainTextResponse(
            "# HELP mock\n"
            f'vllm:num_requests_running{{model_name="mock"}} 0\n'
            f'vllm:num_requests_waiting{{model_name="mock"}} 0\n'
            f'vllm:kv_cache_usage_perc{{model_name="mock"}} 0.1\n'
            f'vllm:num_preemptions_total{{model_name="mock"}} 0\n'
            f'vllm:prefix_cache_queries_total{{model_name="mock"}} {m["prefix_queries"]}\n'
            f'vllm:prefix_cache_hits_total{{model_name="mock"}} {m["prefix_hits"]}\n'
            f'vllm:prompt_tokens_total{{model_name="mock"}} {m["prompt_tokens_total"]}\n'
            f'vllm:generation_tokens_total{{model_name="mock"}} {m["generation_tokens_total"]}\n'
            '# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig\n'
            'vllm:cache_config_info{block_size="16",cache_dtype="auto",enable_prefix_caching="True",'
            'gpu_memory_utilization="0.9",num_cpu_blocks="None",num_gpu_blocks="1000"} 1.0\n')

    @app.get("/version")
    async def version():
        return {"version": "mock-0"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "mock", "object": "model"}]}

    return app


class MockServer:
    """Run the mock in a background thread (tests)."""

    def __init__(self, port: int, **kw):
        self.app = create_app(**kw)
        self.config = uvicorn.Config(self.app, host="127.0.0.1", port=port, log_level="warning")
        self.server = uvicorn.Server(self.config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.url = f"http://127.0.0.1:{port}"

    def __enter__(self):
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                break
            time.sleep(0.05)
        return self

    def __exit__(self, *a):
        self.server.should_exit = True
        self.thread.join(5)

    @property
    def state(self) -> MockState:
        return self.app.state.mock


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-model-len", type=int, default=65536)
    a = ap.parse_args()
    uvicorn.run(create_app(a.max_model_len), host="127.0.0.1", port=a.port, log_level="warning")
