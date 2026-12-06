"""hist_evidence (fixed-state diagnostic): dependency screenshots are taken out of their place and shown again,
in one representation, right before the current screenshot."""
from __future__ import annotations

import pandas as pd
import pytest

from tests.test_links import _images_per_gold_step, _run, _store, linked_task  # noqa: F401  (fixture)
from vagent.memory.history_evidence import crop_box

DEPS = {3: [0], 5: [1, 4], 6: [2]}
BASE = {"budget": 100000, "select": "recent"}   # every history screen fits: only the evidence changes


def _check(r):
    calls = pd.read_parquet(r / "calls.parquet")
    agent = calls[calls.usage_id == "agent"]
    assert agent.unmatched_image_n.sum() == 0
    assert agent["seg_tokens.unmatched_text"].sum() == 0, agent["flags"].tolist()
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()


def _logs(r):
    return [s["evidence_last"] for s in _store(r) if s.get("evidence_last")]


def test_crop_box_is_enlarged_and_clamped():
    assert crop_box((200, 520, 340, 650), (1080, 2400)) == (46, 361, 494, 809)       # 448 x 448 around the box
    l, t, r, b = crop_box((1000, 2300, 1080, 2400), (1080, 2400))
    assert r == 1080 and b == 2400 and r - l == 448                                    # clamped at the corner


def test_drop_removes_dependencies(mock_server, linked_task, tmp_path):
    r = _run(mock_server.url, linked_task, tmp_path, "ev_drop", "hist_evidence", {**BASE, "evidence": "drop"})
    v = _images_per_gold_step(r)
    for t, deps in DEPS.items():
        assert not set(deps) & set(v[t]), (t, v[t])
    assert v[4] == [0, 1, 2, 3, 4]                                                     # no deps: untouched
    _check(r)


def test_full_reinjects_each_dependency_once(mock_server, linked_task, tmp_path):
    r = _run(mock_server.url, linked_task, tmp_path, "ev_full", "hist_evidence", {**BASE, "evidence": "full"})
    v = _images_per_gold_step(r)
    assert v[5] == [0, 1, 2, 3, 4, 5]                    # same set as the full history, deps moved, not doubled
    logs = {l["gold_pos"]: l for l in _logs(r)}
    assert logs[5]["shown"] == [1, 4] and logs[5]["inj_images"] == 2
    _check(r)


@pytest.mark.parametrize("ev", ["crop", "pair", "filler"])
def test_region_representations(mock_server, linked_task, tmp_path, ev):
    from pathlib import Path
    from tests.conftest import make_screen
    if ev == "filler":
        for k in range(3):
            make_screen(Path(linked_task["image_root"]) / f"other_{k}.png", (10, 200, 30 * k), f"other {k}")
    r = _run(mock_server.url, linked_task, tmp_path, f"ev_{ev}", "hist_evidence", {**BASE, "evidence": ev})
    logs = {l["gold_pos"]: l for l in _logs(r)}
    assert logs[3]["shown"] == [0]
    n = {"crop": 1, "filler": 1, "pair": 2}[ev]          # pair: the region before and after the action
    assert logs[3]["inj_images"] == n
    assert logs[5]["inj_images"] == {"crop": 2, "filler": 2, "pair": 3}[ev]   # dep 4's "after" is the current screen
    v = _images_per_gold_step(r)
    assert 0 not in v[3]                                 # the full dependency screenshot is gone
    _check(r)


def test_xml_without_xml_is_skipped_and_logged(mock_server, linked_task, tmp_path):
    r = _run(mock_server.url, linked_task, tmp_path, "ev_xml", "hist_evidence", {**BASE, "evidence": "xml"})
    logs = {l["gold_pos"]: l for l in _logs(r)}
    assert logs[3]["skipped"] == {"0": "no_xml"}   # JSON keys and logs[3]["shown"] == []
    _check(r)


def test_validation():
    from vagent.memory.history_evidence import HistoryEvidencePolicy
    with pytest.raises(ValueError):
        HistoryEvidencePolicy(evidence="half")
    with pytest.raises(ValueError):
        HistoryEvidencePolicy(evidence="full", links="drop")
