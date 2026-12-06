"""AgentBackend interface (docs/agent-runtime-architecture.md §4). The runner only ever calls run_episode()."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

from vagent.core.types import EpisodeRecord, LLMConfig, ToolCall, ToolSpec
from vagent.memory.base import ContextPolicy
from vagent.profiling.recorder import Recorder

FORMAT_FEEDBACK = ("Your previous reply did not contain a valid tool call. "
                   "Respond with exactly one call to one of the provided tools.")
TEXT_FORMAT_FEEDBACK = ('Your previous reply could not be parsed. Reply with exactly one JSON object '
                        '{"name": <tool name>, "arguments": {...}}.')


class AgentBackend(ABC):
    name = "base"
    # Text the harness itself injects into prompts; reported as `harness_injected` by the ledger.
    injected_texts: tuple[str, ...] = ()

    def __init__(self, run_cfg: dict | None = None):
        self.run_cfg = run_cfg or {}

    @abstractmethod
    def run_episode(self, env, tools: list[ToolSpec], policy: ContextPolicy, llm_cfg: LLMConfig,
                    recorder: Recorder) -> EpisodeRecord:
        """Run one episode to termination. Must route every LLM request through llm_cfg.base_url."""


def default_text_parser(content: str) -> ToolCall | None:
    """Text tool-mode: {"name": ..., "arguments": {...}} anywhere in the reply, or a <tool_call> block."""
    if not content:
        return None
    cands = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, flags=re.S)
    cands += [m.group(0) for m in re.finditer(r"\{.*\}", content, flags=re.S)]
    for c in cands:
        try:
            obj = json.loads(c)
        except Exception:
            try:
                import json_repair
                obj = json_repair.loads(c)
            except Exception:
                continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments") or obj.get("args") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            return ToolCall(obj["name"], args if isinstance(args, dict) else {})
    return None


def text_mode_tool_prompt(tools: list[ToolSpec]) -> str:
    lines = ["You can use the following tools. To call one, reply with exactly one JSON object "
             '{"name": <tool name>, "arguments": {...}} and nothing else.']
    for t in tools:
        lines.append(json.dumps({"name": t.name, "description": t.description, "parameters": t.params_schema}))
    return "\n".join(lines)


def make_backend(name: str, run_cfg: dict) -> AgentBackend:
    if name == "openhands":
        from vagent.core.backends.openhands import OpenHandsBackend
        return OpenHandsBackend(run_cfg)
    if name == "minimal":
        from vagent.core.backends.minimal import MinimalBackend
        return MinimalBackend(run_cfg)
    raise ValueError(f"unknown backend {name}")
