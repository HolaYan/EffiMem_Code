"""Minimal loop (~OpenAI client straight to the proxy). Owns prompt construction via ContextPolicy.build().

Uses: (1) protocol-alignment runs whose prompting is single-turn per step (AndroTMem official v1,
doc all-pages reference), which a chat-agent harness cannot express; (2) the fallback backend of
docs/agent-runtime-architecture.md §4 and the second side of the conformance test (§4.4).
"""
from __future__ import annotations

import json
import time

import httpx

from vagent.core.backends.base import (FORMAT_FEEDBACK, TEXT_FORMAT_FEEDBACK, AgentBackend, default_text_parser,
                                       text_mode_tool_prompt)
from vagent.core.types import EpisodeRecord, LLMConfig, Termination, ToolCall, ToolSpec
from vagent.memory.base import Budget, EpisodeState, Event
from vagent.memory.noop import NoOpPolicy


class MinimalBackend(AgentBackend):
    name = "minimal"
    injected_texts = (FORMAT_FEEDBACK, TEXT_FORMAT_FEEDBACK) + NoOpPolicy.injected_texts

    def run_episode(self, env, tools: list[ToolSpec], policy, llm_cfg: LLMConfig, recorder) -> EpisodeRecord:
        t0 = time.time()
        rec = EpisodeRecord(episode_id=env.episode_id, sample_id=env.info.get("sample_id", env.episode_id),
                            dataset=env.info.get("dataset", ""), backend=self.name, policy=policy.name)
        native = llm_cfg.tool_mode == "native"
        sys_prompt = getattr(policy, "system_prompt", None)
        sys_prompt = sys_prompt() if callable(sys_prompt) else env.system_prompt
        if not native and tools and getattr(env, "text_parser", None) is None:
            sys_prompt = sys_prompt + "\n\n" + text_mode_tool_prompt(tools)
        state = EpisodeState(system_prompt=sys_prompt, tool_mode=llm_cfg.tool_mode,
                             image_transport=self.run_cfg.get("image_transport", "file"))
        tool_schemas = [t.openai_schema() for t in tools]
        parser = getattr(env, "text_parser", None) or default_text_parser
        client = httpx.Client(base_url=llm_cfg.base_url, timeout=llm_cfg.request_timeout_s,
                              headers={"Authorization": f"Bearer {llm_cfg.api_key}"})
        obs0 = env.reset()
        policy.on_event(Event("task_obs", obs=obs0))
        consecutive = 0
        try:
            while not env.done:
                if rec.n_llm_calls >= llm_cfg.max_steps:
                    rec.terminated_by = Termination.MAX_STEPS
                    break
                body = {"model": llm_cfg.model, "messages": policy.build(state, Budget())}
                if native and tool_schemas:
                    body["tools"] = tool_schemas
                r = client.post("/chat/completions", json=body)
                rec.n_llm_calls += 1
                if r.status_code != 200:
                    rec.terminated_by, rec.error = Termination.ERROR, f"HTTP {r.status_code}: {r.text[:300]}"
                    break
                msg = r.json()["choices"][0]["message"]
                content = msg.get("content") or ""
                calls: list[ToolCall] = []
                raw_calls = msg.get("tool_calls") or []
                if native:
                    for tc in raw_calls:
                        fn = tc.get("function", {})
                        try:
                            args = json.loads(fn.get("arguments") or "{}")
                            if not isinstance(args, dict):
                                raise ValueError
                            calls.append(ToolCall(fn.get("name", ""), args, tc.get("id", "")))
                        except Exception:
                            pass
                else:
                    c = parser(content)
                    if c is not None:
                        c.call_id = f"t{rec.n_llm_calls}"
                        calls = [c]
                policy.on_event(Event("assistant", content=content, tool_calls=raw_calls if native else None,
                                      reasoning=msg.get("reasoning_content")))
                if not calls or (native and len(calls) != len(raw_calls)):
                    rec.n_format_errors += 1
                    consecutive += 1
                    if native and raw_calls:  # answer every tool_call id to keep the chat well-formed
                        for tc in raw_calls:
                            policy.on_event(Event("tool_result", obs=env.error_obs("Malformed tool call arguments."),
                                                  call_id=tc.get("id"), tool_name=tc.get("function", {}).get("name")))
                    else:
                        fb = (getattr(env, "format_feedback", None) or FORMAT_FEEDBACK) if native else TEXT_FORMAT_FEEDBACK
                        policy.on_event(Event("feedback", content=fb))
                    if consecutive >= llm_cfg.max_consecutive_format_errors:
                        rec.terminated_by = Termination.FORMAT_ERROR
                        break
                    continue
                consecutive = 0
                for c in calls:
                    if env.done:
                        obs = env.error_obs("Episode already finished.")
                    else:
                        obs = env.execute(c)
                    policy.on_event(Event("tool_result", obs=obs, call_id=c.call_id, tool_name=c.name))
            if env.done:
                rec.terminated_by = env.terminated_by
        except httpx.HTTPError as e:
            rec.terminated_by, rec.error = Termination.ERROR, repr(e)
        finally:
            client.close()
        rec.prediction = env.prediction
        rec.steps = list(env.log)
        rec.n_invalid_args = env.info.get("n_invalid_args", 0)
        rec.wall_s = time.time() - t0
        return rec
