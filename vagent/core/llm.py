"""Egress proxy: the single point every LLM request passes through (docs/agent-runtime-architecture.md §4, §6.2, §8).

Harness-agnostic by construction: any harness that speaks the OpenAI HTTP API gets
`base_url = proxy.url_for(episode_id, usage_id)`. The proxy then
  * enforces the run's sampling params and strips harness-specific fields (reproducibility:
    e.g. OpenHands/LiteLLM silently drop temperature=0 and add `prompt_cache_key`);
  * routes the episode to its sticky replica (prefix cache);
  * retries transport errors / 5xx with backoff;
  * detects context overflow (NoOp does not truncate; the episode is terminated instead);
  * runs the PromptLedger on the exact request and records usage straight from vLLM;
  * patches the usage block for harness compatibility (the pinned OpenHands SDK crashes on
    vLLM's `prompt_tokens_details` without `cache_creation_tokens`).
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

import aiohttp
from aiohttp import web

from vagent.profiling.ledger import PromptLedger
from vagent.profiling.recorder import Recorder
from vagent.profiling.registry import SegmentRegistry

# fields a scoring request (usage_id "rehearse": reference-output NLL through prompt_logprobs) may add; such a request
# also keeps its own max_tokens (1) and temperature instead of the run's sampling params.
REHEARSE_FIELDS = {"prompt_logprobs", "add_generation_prompt", "return_token_ids", "temperature"}
ALLOWED_FIELDS = {
    "model", "messages", "tools", "tool_choice", "max_tokens", "max_completion_tokens", "stop",
    "response_format", "n", "logprobs", "top_logprobs", "parallel_tool_calls",
}
OVERFLOW_MARKERS = ("maximum context length", "longer than the maximum model length",
                    "is too long", "context length", "exceeds the model's maximum")


def sticky_replica(episode_id: str, n_replicas: int) -> int:
    return int(hashlib.md5(episode_id.encode()).hexdigest(), 16) % max(n_replicas, 1)


@dataclass
class EpisodeCtx:
    episode_id: str
    replica: int
    registry: SegmentRegistry | None = None
    backend: str = ""
    injected_texts: tuple[str, ...] = ()
    expected_ids_fn: Callable[[], set[str] | None] | None = None
    memory_fn: Callable[[], dict | None] | None = None   # ContextPolicy.memory_view (memory log)
    memory_log: Any = None                                # vagent.memory.log.MemoryLog
    n_calls: int = 0
    overflow: bool = False
    overflow_detail: str = ""
    last_error: str = ""
    extra: dict = field(default_factory=dict)
    # Probe mode (vagent.eval.probe): decides what the *harness* sees. `before(req)` may return a canned
    # response (the model is not called); `after(req, resp)` may replace the model's response. The
    # recorder always keeps the request and the model's own response (or the canned one).
    script: Any = None
    # Optional policy hook (e.g. visual embeddings sent as image_embeds): request -> (request to send, n parts changed).
    # Applied to agent calls right before they leave the proxy; the ledger and the recorder keep the
    # untransformed request (marker images that count exactly like the rows that replace them).
    request_transform: Callable[[dict], tuple[dict, int]] | None = None
    # The one tool the next agent call must call (named tool_choice, constrained decoding in vLLM), or None:
    # the forced final answer at max_steps (backends set env.forced_tool).
    forced_tool_fn: Callable[[], str | None] | None = None
    # v11 baselines (2026-10-29): the last successful agent call (messages, tools, reply, step) for policies that
    # rehearse a proposed compaction on it (Self-GC-adapt: vagent/memory/history_learned.py `rehearse`).
    last_agent: dict | None = None


class EgressProxy:
    def __init__(self, replicas: list[str], served_model: str, recorder: Recorder, ledger: PromptLedger | None,
                 sampling: dict | None = None, max_retries: int = 3, backoff_s: float = 1.0,
                 timeout_s: float = 900.0, host: str = "127.0.0.1", port: int = 0, merge_adjacent_roles: bool = False):
        self.replicas = [r.rstrip("/") for r in replicas]
        # 2026-10-29: readers whose chat template demands strict user/assistant alternation (Gemma 3) - adjacent
        # same-role messages of agent requests are merged (the SDK's format feedback follows a malformed reply as a
        # second user turn); the ledger sees the merged request (same parts, same images).
        self.merge_adjacent_roles = bool(merge_adjacent_roles)
        self.served_model = served_model
        self.recorder = recorder
        self.ledger = ledger
        self.sampling = dict(sampling or {})
        self.max_retries, self.backoff_s, self.timeout_s = max_retries, backoff_s, timeout_s
        self.host, self.port = host, port
        self.episodes: dict[str, EpisodeCtx] = {}
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ledger")
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._runner: web.AppRunner | None = None
        self._session: aiohttp.ClientSession | None = None
        self._ready = threading.Event()

    # ---- lifecycle ---------------------------------------------------------------------------
    def start(self) -> "EgressProxy":
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="egress-proxy")
        self._thread.start()
        if not self._ready.wait(15):
            raise RuntimeError("egress proxy failed to start")
        return self

    def _run_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._loop.run_until_complete(self._astart())
        self._ready.set()
        self._loop.run_forever()

    async def _astart(self) -> None:
        app = web.Application(client_max_size=1024 ** 3)
        app.router.add_post("/ep/{episode}/{usage}/v1/chat/completions", self._handle_chat)
        app.router.add_route("*", "/ep/{episode}/{usage}/v1/{tail:.*}", self._handle_passthrough)
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout_s))
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

    def stop(self) -> None:
        if not self._loop:
            return
        async def _astop():
            await self._session.close()
            await self._runner.cleanup()
        asyncio.run_coroutine_threadsafe(_astop(), self._loop).result(10)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._pool.shutdown(wait=False)

    # ---- episode registration ----------------------------------------------------------------
    def register_episode(self, ctx: EpisodeCtx) -> EpisodeCtx:
        self.episodes[ctx.episode_id] = ctx
        return ctx

    def url_for(self, episode_id: str, usage_id: str = "agent") -> str:
        return f"http://{self.host}:{self.port}/ep/{episode_id}/{usage_id}/v1"

    def replica_for(self, episode_id: str) -> int:
        ctx = self.episodes.get(episode_id)
        return ctx.replica if ctx else sticky_replica(episode_id, len(self.replicas))

    # ---- handlers ----------------------------------------------------------------------------
    @staticmethod
    def merge_roles(messages: list) -> list:
        """Adjacent non-system messages of the same role become one message (content parts concatenated)."""
        def parts(c):
            if c is None:
                return []
            return [{"type": "text", "text": c}] if isinstance(c, str) else list(c)
        out: list = []
        for m in messages or []:
            if out and m.get("role") == out[-1].get("role") and m.get("role") != "system":
                prev = dict(out[-1])
                if m.get("role") == "assistant" and isinstance(prev.get("content"), str) and isinstance(m.get("content"), str):
                    prev["content"] = (prev["content"] + "\n" + m["content"]).strip("\n")
                else:
                    prev["content"] = parts(prev.get("content")) + parts(m.get("content"))
                if m.get("tool_calls") or prev.get("tool_calls"):
                    prev["tool_calls"] = list(prev.get("tool_calls") or []) + list(m.get("tool_calls") or [])
                out[-1] = prev
            else:
                out.append(dict(m))
        return out

    def _prepare(self, body: dict, usage_id: str = "agent") -> dict:
        rehearse = usage_id == "rehearse"
        allowed = ALLOWED_FIELDS | (REHEARSE_FIELDS if rehearse else set())
        req = {k: v for k, v in body.items() if k in allowed}
        if self.merge_adjacent_roles and usage_id == "agent" and isinstance(req.get("messages"), list):
            req["messages"] = self.merge_roles(req["messages"])
        req["model"] = self.served_model
        req["stream"] = False
        for k, v in self.sampling.items():
            if v is None or (rehearse and k != "seed"):
                continue
            if k == "max_tokens":
                req.pop("max_completion_tokens", None)
            req[k] = v
        return req

    async def _handle_chat(self, request: web.Request) -> web.Response:
        episode_id = request.match_info["episode"]
        usage_id = request.match_info["usage"]
        ctx = self.episodes.get(episode_id)
        body = await request.json()
        req = self._prepare(body, usage_id)
        forced = ctx.forced_tool_fn() if (ctx is not None and ctx.forced_tool_fn and usage_id == "agent") else None
        if forced and any((t.get("function") or {}).get("name") == forced for t in req.get("tools") or []):
            req["tool_choice"] = {"type": "function", "function": {"name": forced}}
        replica = self.replica_for(episode_id)
        call_id = uuid.uuid4().hex[:16]
        step = ctx.registry.current_step if (ctx and ctx.registry) else None
        # snapshot what the policy expects *now*, before the env moves on
        expected = None
        if ctx and ctx.expected_ids_fn and usage_id == "agent":
            try:
                expected = ctx.expected_ids_fn()
            except Exception:
                expected = None

        mem_view = None
        if ctx and ctx.memory_fn and ctx.memory_log is not None and usage_id == "agent":
            try:
                mem_view = ctx.memory_fn()
            except Exception:
                mem_view = None

        script = ctx.script if (ctx is not None and usage_id == "agent") else None
        canned = None
        if script is not None:
            canned = script.before(req)
        t0 = time.time()
        if canned is not None:  # replayed response: no model call -> no usage in the call row
            canned = dict(canned)
            canned["usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            status, resp_json, err, retries = 200, canned, None, 0
        else:
            fwd, n_transformed, terr = req, 0, None
            if ctx is not None and ctx.request_transform is not None and usage_id == "agent":
                try:
                    fwd, n_transformed = await asyncio.get_running_loop().run_in_executor(
                        self._pool, ctx.request_transform, req)
                except Exception as e:  # a TRACE run must never silently send the marker images instead
                    terr = f"request_transform failed: {e!r}"[:500]
            if terr is not None:
                status, resp_json, err, retries = 500, None, terr, 0
            else:
                status, resp_json, err, retries = await self._forward(replica, fwd)
        latency = time.time() - t0

        usage = ((resp_json or {}).get("usage") or {}) if canned is None else {}
        details = usage.get("prompt_tokens_details") or {}
        prompt_tokens = usage.get("prompt_tokens")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        choice = ((resp_json or {}).get("choices") or [{}])[0]
        msg = choice.get("message") or {}

        overflow = status == 400 and any(mk in (err or "").lower() for mk in OVERFLOW_MARKERS)
        if ctx:
            ctx.n_calls += 1
            if usage_id == "agent" and status == 200 and msg:
                ctx.last_agent = {"call_id": call_id, "step": step, "messages": req.get("messages"),
                                  "tools": req.get("tools"), "reply": msg, "prompt_tokens": prompt_tokens}
            if overflow:
                ctx.overflow, ctx.overflow_detail = True, (err or "")[:500]
            elif err:
                ctx.last_error = (err or "")[:500]

        row: dict[str, Any] = {
            "call_id": call_id, "episode_id": episode_id, "usage_id": usage_id, "step": step,
            "backend": ctx.backend if ctx else "", "replica": replica, "model": self.served_model,
            "t_start": t0, "latency_s": latency, "http_status": status, "retries": retries,
            "error": (err or "")[:500] or None, "context_overflow": overflow,
            "prompt_tokens": prompt_tokens, "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": cached,
            "computed_prompt_tokens": (prompt_tokens - (cached or 0)) if prompt_tokens is not None else None,
            "finish_reason": choice.get("finish_reason"),
            "tool_call_ok": bool(msg.get("tool_calls")) if req.get("tools") else None,
            "n_tools": len(req.get("tools") or []),
        }
        if script is not None:
            row["probe"] = "replayed" if canned is not None else "model"
        if canned is None and ctx is not None and ctx.request_transform is not None and usage_id == "agent":
            row["n_transformed_parts"] = n_transformed
        led = None
        if self.ledger is not None:
            try:
                led = await asyncio.get_running_loop().run_in_executor(
                    self._pool, lambda: self.ledger.account(
                        req, ctx.registry if ctx else None,
                        injected_texts=ctx.injected_texts if ctx else (),
                        expected_ids=expected, prompt_tokens=prompt_tokens))
                row.update(led.to_row())
                row["image_pixels"] = sum(d["size"][0] * d["size"][1] for d in led.image_details)
                row["image_match"] = ",".join(d["how"] for d in led.image_details)
                if led.expected_missing or led.expected_extra:
                    row["expected_missing"] = led.expected_missing[:20]
                    row["expected_extra"] = led.expected_extra[:20]
            except Exception as e:  # never break the agent because of accounting
                row["ledger_exception"] = repr(e)[:300]
                row["flags"] = "ledger_exception"
        if mem_view is not None and led is not None:
            try:
                rec = ctx.memory_log.build(call_id=call_id, step=step, row=row, view=mem_view, led=led,
                                           registry=ctx.registry)
                self.recorder.record_memory(episode_id, rec)
            except Exception as e:  # never break the agent because of logging
                row["memory_log_exception"] = repr(e)[:300]
        out_json = resp_json
        if usage_id == "agent" and canned is None and status == 200 and resp_json is not None:
            from vagent.core.repair import repair_response   # 2026-10-31: tool-call syntax repair, all readers alike
            out_json, n_rep = repair_response(resp_json, req)
            if n_rep:
                row["n_repaired"] = n_rep
        if script is not None and canned is None and status == 200 and resp_json is not None:
            base_json = out_json
            out_json = script.after(req, base_json)
            if out_json is not base_json:
                row["probe"] = "forced"
                row["probe_returned"] = json.dumps(((out_json.get("choices") or [{}])[0].get("message") or {})
                                                   .get("tool_calls"), default=str)[:500]
        self.recorder.record_call(row, request=req, response=resp_json)

        if resp_json is None:
            return web.json_response({"error": {"message": err, "type": "proxy_error"}}, status=status or 502)
        if status != 200:
            return web.json_response(resp_json, status=status)
        return web.json_response(_compat_usage(out_json))

    async def _forward(self, replica: int, req: dict) -> tuple[int, dict | None, str | None, int]:
        url = self.replicas[replica] + "/v1/chat/completions"
        last_err, retries = None, 0
        for attempt in range(self.max_retries + 1):
            try:
                async with self._session.post(url, json=req) as r:
                    text = await r.text()
                    try:
                        data = json.loads(text)
                    except Exception:
                        data = None
                    if r.status >= 500:
                        last_err = f"HTTP {r.status}: {text[:300]}"
                        raise _Retry()
                    if r.status != 200:
                        msg = (data or {}).get("error", {}).get("message") if isinstance(data, dict) else None
                        if isinstance((data or {}).get("message"), str):
                            msg = data["message"]
                        return r.status, data, msg or text[:500], retries
                    return 200, data, None, retries
            except (_Retry, aiohttp.ClientError, asyncio.TimeoutError) as e:
                if not isinstance(e, _Retry):
                    last_err = repr(e)
                if attempt < self.max_retries:
                    retries += 1
                    await asyncio.sleep(self.backoff_s * (2 ** attempt))
        return 502, None, last_err, retries

    async def _handle_passthrough(self, request: web.Request) -> web.Response:
        replica = self.replica_for(request.match_info["episode"])
        url = self.replicas[replica] + "/v1/" + request.match_info["tail"]
        try:
            async with self._session.request(request.method, url, data=await request.read()) as r:
                return web.Response(status=r.status, body=await r.read(), content_type=r.content_type)
        except aiohttp.ClientError as e:
            return web.json_response({"error": {"message": repr(e)}}, status=502)


class _Retry(Exception):
    pass


def _compat_usage(resp: dict) -> dict:
    resp = copy.deepcopy(resp)
    u = resp.get("usage")
    if isinstance(u, dict):
        d = u.get("prompt_tokens_details")
        if not isinstance(d, dict):
            d = {"cached_tokens": 0}
        for k in ("cached_tokens", "cache_creation_tokens"):
            if d.get(k) is None:
                d[k] = 0
        u["prompt_tokens_details"] = d
    return resp
