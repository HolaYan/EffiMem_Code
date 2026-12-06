"""Fault injection (docs/agent-runtime-architecture.md §6.3): every checker must fire on the error it is meant to catch."""
from __future__ import annotations

import copy

from PIL import Image

from tests.canary.test_canary import build_canary
from vagent.core.types import Category as C
from vagent.core.vision import to_data_url
from vagent.memory.noop import NoOpPolicy
from vagent.profiling.checks import overhead_shape
from vagent.profiling.counters import ApproxCounter
from vagent.profiling.ledger import PromptLedger


def _img_parts(req):
    for m in req["messages"]:
        if isinstance(m.get("content"), list):
            for p in m["content"]:
                if p.get("type") == "image_url":
                    yield p


def _account(reg, req, policy, **kw):
    return PromptLedger(ApproxCounter()).account(req, reg, injected_texts=NoOpPolicy.injected_texts,
                                                 expected_ids=policy.expected_contents(), **kw)


def test_base64_reencode_matches_by_pixel_hash(tmp_path):
    reg, policy, req = build_canary(tmp_path)
    for p in _img_parts(req):
        p["image_url"]["url"] = to_data_url(Image.open(p["image_url"]["url"][7:]))
    led = _account(reg, req, policy)
    assert [d["how"] for d in led.image_details] == ["pixel_hash", "pixel_hash"]
    assert led.flags == []


def test_jpeg_matches_by_phash(tmp_path):
    reg, policy, req = build_canary(tmp_path)
    for p in _img_parts(req):
        p["image_url"]["url"] = to_data_url(Image.open(p["image_url"]["url"][7:]), fmt="JPEG", quality=60)
    led = _account(reg, req, policy)
    assert all(d["how"].startswith("phash") for d in led.image_details)
    assert led.unmatched_image_n == 0


def test_resize_is_flagged_and_still_classified(tmp_path):
    reg, policy, req = build_canary(tmp_path)
    parts = list(_img_parts(req))
    im = Image.open(parts[1]["image_url"]["url"][7:]).resize((320, 240))
    parts[1]["image_url"]["url"] = to_data_url(im)
    led = _account(reg, req, policy)
    assert "resized_image" in led.flags and led.resized_image_n == 1
    # counted on the pixels actually sent: 320x240 -> smart_resize 320x256 -> 10*8 + 2
    assert led.seg_tokens[C.OBS_CURRENT_IMAGE] == 10 * 8 + 2


def test_text_prefix_is_unmatched(tmp_path):
    reg, policy, req = build_canary(tmp_path)
    req = copy.deepcopy(req)
    user = req["messages"][1]
    user["content"][0]["text"] = "HARNESS SAYS: " + user["content"][0]["text"]
    led = _account(reg, req, policy)
    assert "unmatched_text" in led.flags and led.seg_tokens[C.UNMATCHED_TEXT] == 3
    assert led.seg_tokens[C.TASK_INSTRUCTION] == 6


def test_unknown_image_is_unmatched(tmp_path):
    import numpy as np
    reg, policy, req = build_canary(tmp_path)
    noise = Image.fromarray((np.random.RandomState(0).rand(300, 300, 3) * 255).astype("uint8"))
    req["messages"][1]["content"].append({"type": "image_url", "image_url": {"url": to_data_url(noise)}})
    led = _account(reg, req, policy)
    assert "unmatched_image" in led.flags and led.seg_tokens[C.UNMATCHED_IMAGE] > 0


def test_dropped_history_is_expected_mismatch(tmp_path):
    reg, policy, req = build_canary(tmp_path)
    req["messages"][1]["content"] = [p for p in req["messages"][1]["content"] if p["type"] != "image_url"]
    led = _account(reg, req, policy)
    assert "expected_mismatch" in led.flags and led.expected_missing == ["canary/a"]


def test_ledger_error_flag(tmp_path):
    reg, policy, req = build_canary(tmp_path)
    total = PromptLedger(ApproxCounter()).account(req, reg).total
    led = _account(reg, req, policy, prompt_tokens=int(total * 1.05))
    assert "ledger_error" in led.flags


def test_overhead_shape():
    good = [{"n_messages": n, "seg_tokens.template_overhead": 5 * n + 12} for n in range(2, 30, 2)]
    assert not overhead_shape(good)["flag"]
    bad = good + [{"n_messages": 30, "seg_tokens.template_overhead": 5 * 30 + 12 + 400}]
    assert overhead_shape(bad)["flag"]
