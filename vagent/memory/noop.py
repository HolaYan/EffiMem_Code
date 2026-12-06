"""NoOp: full history, never rewritten (prefix-stable => prefix-cache friendly). The v0 baseline."""
from __future__ import annotations

from vagent.core.messages import segs_to_parts
from vagent.memory.base import Budget, ContextPolicy, EpisodeState

TOOL_IMAGES_NOTE = "[Images returned by the tool:]"
TEXT_MODE_RESULT = "Tool result:"


class NoOpPolicy(ContextPolicy):
    name = "noop"
    injected_texts = (TOOL_IMAGES_NOTE, TEXT_MODE_RESULT)

    def build(self, state: EpisodeState, budget: Budget) -> list[dict]:
        tr = state.image_transport
        msgs: list[dict] = [{"role": "system", "content": state.system_prompt}]
        for ev in self.events:
            if ev.type == "task_obs":
                msgs.append({"role": "user", "content": segs_to_parts(ev.obs.segments, tr)})
            elif ev.type == "assistant":
                m = {"role": "assistant", "content": ev.content or ""}
                if ev.tool_calls and state.tool_mode == "native":
                    m["tool_calls"] = ev.tool_calls
                msgs.append(m)
            elif ev.type == "tool_result":
                texts = [s for s in ev.obs.segments if not s.is_image]
                imgs = [s for s in ev.obs.segments if s.is_image]
                if state.tool_mode == "native":
                    msgs.append({"role": "tool", "tool_call_id": ev.call_id,
                                 "content": segs_to_parts(texts, tr) or [{"type": "text", "text": ""}]})
                    if imgs:
                        msgs.append({"role": "user", "content": [{"type": "text", "text": TOOL_IMAGES_NOTE}]
                                     + segs_to_parts(imgs, tr)})
                else:
                    msgs.append({"role": "user", "content": [{"type": "text", "text": TEXT_MODE_RESULT}]
                                 + segs_to_parts(ev.obs.segments, tr)})
            elif ev.type == "feedback":
                msgs.append({"role": "user", "content": ev.content or ""})
        return msgs

    def expected_contents(self) -> set[str] | None:
        # full history: every segment the env has emitted so far
        return self.env.registry.all_ids() if self.env is not None else None
