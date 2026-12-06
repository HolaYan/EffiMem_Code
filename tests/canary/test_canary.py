"""Canary episode (docs/agent-runtime-architecture.md §6.3): synthetic content with hand-checked per-category token counts.

Counter: ApproxCounter (Qwen3-VL rule: factor 32, +2 vision specials; words/punct = 1 token).
  image A 448x448 -> (448/32)^2 = 196 + 2 = 198
  image B 640x480 -> (640/32)*(480/32) = 300 + 2 = 302
Every backend must reproduce exactly these numbers on this episode.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from vagent.core.types import Category as C, Kind, Observation, Segment
from vagent.memory.base import Budget, EpisodeState, Event
from vagent.memory.noop import NoOpPolicy
from vagent.profiling.counters import ApproxCounter
from vagent.profiling.ledger import PromptLedger
from vagent.profiling.registry import SegmentRegistry

SYSTEM = "You are a test agent."                 # You are a test agent .          -> 6
TASK = "Question: what is shown?"                # Question : what is shown ?       -> 6
TOOL_TEXT = "[page 1]"                            # [ page 1 ]                       -> 4
TOOLS = [{"type": "function", "function": {"name": "view", "description": "view a page",
                                            "parameters": {"type": "object", "properties": {"page": {"type": "integer"}}}}}]


class _Env:
    def __init__(self, reg):
        self.registry = reg


def build_canary(tmp: Path, same_image_twice: bool = False):
    Image.new("RGB", (448, 448), (200, 30, 30)).save(tmp / "a.png")
    Image.new("RGB", (640, 480), (30, 200, 30)).save(tmp / "b.png")
    reg = SegmentRegistry("canary")
    task = reg.register(Segment("canary/task", Kind.TASK, 0, text=TASK))
    img_a = reg.register(Segment("canary/a", Kind.OBS_IMAGE, 0, image_path=str(tmp / "a.png")))
    policy = NoOpPolicy(env=_Env(reg))
    policy.on_event(Event("task_obs", obs=Observation([task, img_a])))
    tc = [{"id": "c1", "type": "function", "function": {"name": "view", "arguments": json.dumps({"page": 1})}}]
    policy.on_event(Event("assistant", content="", tool_calls=tc))
    reg.set_step(1)
    t1 = reg.register(Segment("canary/t1", Kind.OBS_TEXT, 1, text=TOOL_TEXT, meta={"tool_result": True}))
    img_b = reg.register(Segment("canary/b", Kind.OBS_IMAGE, 1,
                                 image_path=str(tmp / ("a.png" if same_image_twice else "b.png"))))
    policy.on_event(Event("tool_result", obs=Observation([t1, img_b]), call_id="c1", tool_name="view"))
    state = EpisodeState(system_prompt=SYSTEM, tool_mode="native")
    req = {"messages": policy.build(state, Budget()), "tools": TOOLS}
    return reg, policy, req


def test_canary_exact_counts(tmp_path):
    reg, policy, req = build_canary(tmp_path)
    counter = ApproxCounter()
    led = PromptLedger(counter).account(req, reg, injected_texts=NoOpPolicy.injected_texts,
                                        expected_ids=policy.expected_contents())
    t = led.seg_tokens
    assert t[C.SYSTEM_PROMPT] == 6
    assert t[C.TASK_INSTRUCTION] == 6
    assert t[C.HIST_IMAGE] == 198
    assert t[C.OBS_CURRENT_IMAGE] == 302
    assert t[C.OBS_CURRENT_TEXT] == 4
    assert t[C.HARNESS_INJECTED] == 8          # "[Images returned by the tool:]"
    assert t[C.HIST_ACTION] == 25              # {"name": "view", "arguments": "{\"page\": 1}"}: 25 words/punct
    assert t[C.TOOL_SCHEMA] == counter.tools_tokens(TOOLS) > 0
    assert t[C.UNMATCHED_IMAGE] == t[C.UNMATCHED_TEXT] == 0
    assert t[C.TEMPLATE_OVERHEAD] > 0
    assert sum(t.values()) == led.total
    assert led.flags == []


def test_canary_matches_mock_server(tmp_path):
    """The mock server computes prompt_tokens independently from the rendered request."""
    from tests.mock_vllm import MockState
    reg, policy, req = build_canary(tmp_path)
    st = MockState(10 ** 6, ApproxCounter())
    total, _ = st.count(req)
    led = PromptLedger(ApproxCounter()).account(req, reg, prompt_tokens=total)
    assert led.total == total and led.ledger_error == 0


def test_identical_images_assigned_in_order(tmp_path):
    reg, policy, req = build_canary(tmp_path, same_image_twice=True)
    led = PromptLedger(ApproxCounter()).account(req, reg, expected_ids=policy.expected_contents())
    assert led.matched_ids.count("canary/a") == 1 and led.matched_ids.count("canary/b") == 1
    assert led.seg_tokens[C.HIST_IMAGE] == 198 and led.seg_tokens[C.OBS_CURRENT_IMAGE] == 198
    assert "expected_mismatch" not in led.flags
