"""Exp C pilot labels: a stale entity (earlier step) vs a premature one (later step) vs format."""
from __future__ import annotations

from vagent.profiling.error_taxonomy import classify, task_entities

XML = ('<hierarchy><node text="" bounds="[0,0][1080,2000]"><node text="\u5c0f\u6797" bounds="[0,100][500,200]"/>'
       '<node text="\u641c\u7d22" bounds="[600,100][1000,200]"/><node text="Luna" bounds="[0,300][500,400]"/></node></hierarchy>')


def step(action, **kw):
    return {"step_index": kw.pop("sid"), "actionForm": {"action": action, **kw}, "image_xml": XML}


TASK = {"instruction_en": 'Search "\u65b0\u80fd\u6e90\u8f66\u5e02\u573a", then share it with \u5c0f\u6797 and Luna',
        "steps": [step("text", sid="1", value="\u65b0\u80fd\u6e90\u8f66\u5e02\u573a"),        # 0
                  step("tap", sid="2", x=800, y=150, bbox=[600, 100, 1000, 200]),   # 1: search
                  step("tap", sid="3", x=250, y=150, bbox=[0, 100, 500, 200]),      # 2: contact name
                  step("text", sid="4", value="Luna"),                # 3
                  step("tap", sid="5", x=250, y=350, bbox=[0, 300, 500, 400])]}     # 4: Luna


def lab(pred, i):
    return classify(pred, TASK["steps"][i], task_entities(TASK), i)[0]


def test_text_labels():
    assert lab({"action": "text", "value": "\u65b0\u80fd\u6e90\u8f66\u5e02\u573a"}, 3) == "text_stale"       # earlier search term reused
    assert lab({"action": "text", "value": "Luna - share link"}, 3) == "text_partial"
    assert lab({"action": "text", "value": "\u5b8c\u5168\u65e0\u5173"}, 3) == "text_content"
    assert lab({"action": "tap", "x": 1, "y": 1}, 3) == "action_type"


def test_tap_labels():
    assert lab({"action": "tap", "x": 250, "y": 350}, 1) == "tap_premature"   # Luna is touched later (step 4)
    assert lab({"action": "tap", "x": 800, "y": 150}, 4) == "tap_stale"       # Search was touched at step 1
    assert lab({"action": "tap", "x": 520, "y": 150}, 2) == "tap_near"        # inside 2x the gold bbox
