"""Harness-agnostic core types (docs/agent-runtime-architecture.md §4, §5.1)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable


class Kind:
    """What an env/policy-produced segment *is*. The ledger maps kind + step to a category."""

    TASK = "task"            # task instruction / question
    OBS_TEXT = "obs_text"    # observation text (OCR, XML, a11y, tool text output)
    OBS_IMAGE = "obs_image"  # observation image (screenshot, page, crop)
    MEMORY = "memory"        # content injected by a ContextPolicy (v0: AndroTMem official history)


class Category:
    """Fixed token categories (docs/agent-runtime-architecture.md §6.2). Later memory methods reuse the same enum."""

    SYSTEM_PROMPT = "system_prompt"
    TOOL_SCHEMA = "tool_schema"
    TASK_INSTRUCTION = "task_instruction"
    OBS_CURRENT_IMAGE = "obs_current_image"
    OBS_CURRENT_TEXT = "obs_current_text"
    HIST_IMAGE = "hist_image"
    HIST_TEXT_OBS = "hist_text_obs"
    HIST_ACTION = "hist_action"
    HIST_REASONING = "hist_reasoning"
    HIST_TOOL_RESULT = "hist_tool_result"
    MEMORY_INJECTED = "memory_injected"
    TEMPLATE_OVERHEAD = "template_overhead"
    # Text a backend (harness) injects on its own, declared via AgentBackend.injected_texts.
    # Kept separate so "harness overhead" is reportable instead of hiding in unmatched_text.
    HARNESS_INJECTED = "harness_injected"
    UNMATCHED_IMAGE = "unmatched_image"
    UNMATCHED_TEXT = "unmatched_text"

    ALL = (
        SYSTEM_PROMPT, TOOL_SCHEMA, TASK_INSTRUCTION, OBS_CURRENT_IMAGE, OBS_CURRENT_TEXT,
        HIST_IMAGE, HIST_TEXT_OBS, HIST_ACTION, HIST_REASONING, HIST_TOOL_RESULT,
        MEMORY_INJECTED, TEMPLATE_OVERHEAD, HARNESS_INJECTED, UNMATCHED_IMAGE, UNMATCHED_TEXT,
    )


@dataclass
class Segment:
    """One unit of content an env (or policy) emits. Registered in the SegmentRegistry."""

    id: str
    kind: str
    step: int
    text: str | None = None
    image_path: str | None = None  # absolute path of the PNG on disk
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def is_image(self) -> bool:
        return self.image_path is not None


@dataclass
class Observation:
    segments: list[Segment] = field(default_factory=list)
    is_error: bool = False

    @property
    def text(self) -> str:
        return "\n".join(s.text for s in self.segments if s.text)

    @property
    def images(self) -> list[Segment]:
        return [s for s in self.segments if s.is_image]


@dataclass
class ToolSpec:
    """Tools are defined once, here. Each backend translates them to its own format."""

    name: str
    description: str
    params_schema: dict  # JSON schema (type=object)
    fn: Callable[[dict], Observation]
    terminal: bool = False  # e.g. finish: ends the episode

    def openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description,
                         "parameters": self.params_schema},
        }


@dataclass
class ToolCall:
    name: str
    args: dict
    call_id: str = ""


@dataclass
class StepRecord:
    step: int
    tool: str
    args: dict
    obs_text: str
    n_images: int
    is_error: bool
    t: float = field(default_factory=time.time)
    info: dict = field(default_factory=dict)


class Termination:
    FINISH = "finish"                  # agent called the terminal tool
    ENV_DONE = "env_done"              # env ran out (e.g. replayed trajectory ended)
    MAX_STEPS = "max_steps"
    FORMAT_ERROR = "format_error"      # K consecutive malformed tool calls
    CONTEXT_OVERFLOW = "context_overflow"  # prompt > max-model-len (NoOp does NOT truncate)
    ERROR = "error"


@dataclass
class EpisodeRecord:
    episode_id: str
    sample_id: str
    dataset: str
    backend: str
    policy: str
    status: str = "done"          # done | failed
    terminated_by: str = ""
    prediction: Any = None
    steps: list[StepRecord] = field(default_factory=list)
    n_llm_calls: int = 0
    n_format_errors: int = 0
    n_invalid_args: int = 0
    wall_s: float = 0.0
    error: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LLMConfig:
    base_url: str             # the egress-proxy URL for this episode (never vLLM directly)
    model: str                # served model name
    api_key: str = "EMPTY"
    max_steps: int = 30
    tool_mode: str = "native"  # native | text  (docs/agent-runtime-architecture.md §4)
    max_consecutive_format_errors: int = 3
    request_timeout_s: float = 600.0
