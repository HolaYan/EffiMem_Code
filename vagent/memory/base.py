"""Memory / context-policy interfaces (docs/agent-runtime-architecture.md §7). Harness-agnostic.

A ContextPolicy decides what goes into the next prompt. v0 ships NoOp (full history) plus two
protocol-alignment policies (AndroTMem official v1, doc all-pages reference). Everything a
policy injects that is not an env segment must be registered (Kind.MEMORY) or declared in
`injected_texts`, so the ledger can classify it.
"""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from vagent.core.types import Kind, Observation, Segment


@dataclass
class Event:
    type: str                       # task_obs | assistant | tool_result | feedback
    obs: Observation | None = None
    content: str | None = None      # assistant text / feedback text
    tool_calls: list[dict] | None = None  # OpenAI-format tool calls (assistant)
    reasoning: str | None = None
    call_id: str | None = None      # tool_result
    tool_name: str | None = None


@dataclass
class EpisodeState:
    system_prompt: str
    events: list[Event] = field(default_factory=list)
    tool_mode: str = "native"       # native | text
    image_transport: str = "file"


@dataclass
class Budget:
    max_prompt_tokens: int | None = None  # v0: unused by NoOp (no truncation)


MEMORY_OPS = ("add", "evict", "summarize", "compress", "retrieve")


class ContextPolicy(ABC):
    name = "base"
    injected_texts: tuple[str, ...] = ()
    # Why a segment that was in the previous prompt is not in this one, when the policy did not log an
    # explicit op for it (see memory/log.py). Policies with a window/budget should set something specific.
    implicit_evict_reason = "not_in_context"

    def __init__(self, env=None, **cfg: Any):
        self.env = env
        self.cfg = cfg
        self.events: list[Event] = []
        self._ops: list[dict] = []
        self._ops_lock = threading.Lock()

    def on_event(self, ev: Event) -> None:
        self.events.append(ev)

    @abstractmethod
    def build(self, state: EpisodeState, budget: Budget) -> list[dict]:
        """OpenAI-format messages for the next call (used by loops that own prompt construction)."""

    def tools(self) -> list:
        """Extra tools (vagent ToolSpec) this policy offers the agent, e.g. `recall`. Default: none.
        The runner hands them to the env (Env.extra_tools), so they are dispatched, validated, logged
        and step-counted exactly like env tools."""
        return []

    def aux_llm_calls(self) -> list[dict]:
        """Calls made to maintain memory itself. They go through the proxy with usage_id != 'agent',
        so they are already recorded separately; policies may return extra bookkeeping here."""
        return []

    def expected_contents(self) -> set[str] | None:
        """Segment IDs the next agent prompt should contain (checked against the ledger, §6.3).
        None = no expectation."""
        return None

    def filter_view(self, view):
        """Hook for harnesses that own prompt construction (OpenHands condenser). NoOp: identity."""
        return view

    # ---- memory state / operation log -------------
    # The egress proxy calls `memory_view()` for every agent call, at the same instant as
    # `expected_contents()`, and writes the result (joined with the ledger) to memory/<episode>.jsonl.
    #   * `snapshot()`   = the memory the policy intends to put in the next prompt. The default is derived
    #                      from `expected_contents()` + the segment registry, so every policy that already
    #                      declares its contents gets a state log for free.
    #   * `record_op()`  = explicit operations (summarize / compress / retrieve / evict-with-reason, aux
    #                      LLM call ids, token deltas). add/evict that the policy does NOT log are inferred
    #                      by diffing consecutive snapshots.
    #   * `store_state()`= optional structured payload for policies that keep memory outside the prompt
    #                      segments (summary text, anchors, a vector store index...). Must be JSON-able.
    def record_op(self, op: str, seg_ids=(), *, new_ids=(), tokens_before: int | None = None,
                  tokens_after: int | None = None, reason: str | None = None, aux_call_ids=(),
                  **meta: Any) -> None:
        """Log one memory operation. Call it from build()/filter_view()/on_event() when the policy acts.

        `seg_ids` = the segments the op consumes/affects (evicted, summarized, compressed, retrieved-from);
        `new_ids` = the segments it produces (the summary, the compressed item, the retrieved crops).
        Token counts default to what the ledger measured for those ids."""
        if op not in MEMORY_OPS:
            raise ValueError(f"unknown memory op {op!r}; expected one of {MEMORY_OPS}")
        rec = {"op": op, "seg_ids": list(seg_ids), "new_ids": list(new_ids), "tokens_before": tokens_before, "tokens_after": tokens_after,
               "reason": reason, "aux_call_ids": list(aux_call_ids), "implicit": False}
        if meta:
            rec["meta"] = meta
        with self._ops_lock:
            self._ops.append(rec)

    def pop_ops(self) -> list[dict]:
        with self._ops_lock:
            ops, self._ops = self._ops, []
        return ops

    def store_state(self) -> Any | None:
        return None

    def snapshot(self) -> dict:
        """Structured memory state: one item per segment the policy wants in the next prompt."""
        ids = self.expected_contents()
        reg = getattr(self.env, "registry", None)
        if ids is None or reg is None:
            return {"items": None}
        lock = getattr(reg, "_lock", None)
        if lock is not None:  # the proxy thread reads while the env thread registers new segments
            with lock:
                segs = list(reg.by_id.values())
        else:
            segs = list(reg.by_id.values())
        items = [_item(seg) for seg in segs if seg.id in ids]
        seen = {it["id"] for it in items}
        items += [{"id": i, "kind": "unregistered", "step": None, "is_image": False, "meta": {}}
                  for i in sorted(ids - seen)]
        state: dict[str, Any] = {"items": items}
        store = self.store_state()
        if store is not None:
            state["store"] = store
        return state

    def memory_view(self) -> dict:
        return {"state": self.snapshot(), "explicit_ops": self.pop_ops(),
                "implicit_evict_reason": self.implicit_evict_reason}


def _small_meta(meta: dict) -> dict:
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if isinstance(v, (bool, int, float)) or v is None:
            out[k] = v
        elif isinstance(v, str):
            out[k] = v[:80]
        elif isinstance(v, (list, tuple)) and len(v) <= 6 and all(isinstance(x, (int, float, str)) for x in v):
            out[k] = list(v)
    return out


def _item(seg: Segment) -> dict:
    it = {"id": seg.id, "kind": seg.kind, "step": seg.step, "is_image": seg.is_image, "meta": _small_meta(seg.meta)}
    if not seg.is_image and seg.text and seg.kind == Kind.MEMORY:
        it["preview"] = seg.text[:160]  # injected memory text is what a reader wants to see
    return it


class MemoryStore(ABC):
    @abstractmethod
    def write(self, ev: Event) -> None: ...

    @abstractmethod
    def read(self, query: Any, budget: Budget) -> list[Segment]:
        """May return image crops + anchors."""
