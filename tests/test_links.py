"""hist_images links=oracle|drop (gold-dependency ablations) and the dependency-presence analysis."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tests.conftest import base_cfg, make_screen
from vagent.runner import run


# Real AndroTMem GT: step_index is "1" for the first step and a UUID for every later one, and
# links[].source is the source step's step_index. UUIDs contain digits on purpose (a parser that pulls
# digits out of the string would get a wrong step).
UUIDS = ["1"] + [f"{k}a{k}c9d2e-77{k}1-4b3f-9e0{k}-1234567890a{k}" for k in range(1, 7)]


@pytest.fixture(params=["int_ids", "uuid_ids"])
def linked_task(tmp_path, request) -> dict:
    """One 7-step task; step 3 depends on step 0, step 5 on steps 1 and 4, step 6 on 2 (positions).
    Run once with integer step ids (and a "step_4" source) and once with the real UUID format."""
    root = tmp_path / "atm_links"
    (root / "images").mkdir(parents=True)
    sid = (lambda k: k) if request.param == "int_ids" else (lambda k: UUIDS[k])
    src4 = "step_4" if request.param == "int_ids" else UUIDS[4]
    links = {3: [{"source": sid(0), "relation": "entity_binding", "is_critical": True}],
             5: [{"source": sid(1), "relation": "context_use"}, {"source": src4, "relation": "context_use"}],
             6: [{"source": sid(2), "relation": "subgoal_prerequisite"}]}
    steps = []
    for k in range(7):
        make_screen(root / "images" / f"s{k}.png", (30 * k % 255, 80, 160), f"screen {k}")
        form = {"action": "tap", "x": 270, "y": 585, "bbox": [200, 520, 340, 650]} if k < 6 else {"action": "FINISH"}
        steps.append({"step_index": sid(k), "image_name": f"s{k}.png", "actionForm": form,
                      "extra_info": {"links": links.get(k, [])}})
    task = {"task_id": "L0", "instruction_en": "Do the linked task.", "steps": steps}
    (root / "gt.jsonl").write_text(json.dumps(task))
    return {"gt_file": str(root / "gt.jsonl"), "image_root": str(root / "images")}


def _run(url, data, tmp_path, name, policy="noop", policy_cfg=None):
    ds = {"name": "androtmem", "protocol": "agent", **data}
    cfg = base_cfg(url, ds, tmp_path, backend="openhands", policy=policy, policy_cfg=policy_cfg or {},
                   probe={"mode": "teacher"}, name=name)
    return run(cfg)


def _images_per_gold_step(run_dir):
    """gold step being decided -> sorted gold steps of the screenshots in that prompt."""
    from vagent.profiling.dependency import prompt_images_by_gold_step
    from vagent.profiling.recorder import Recorder
    (recs,) = Recorder(run_dir).load_memory().values()
    return {t: sorted(p) for t, p in prompt_images_by_gold_step(recs).items()}


def test_oracle_and_drop_link_views(mock_server, linked_task, tmp_path):
    noop = _run(mock_server.url, linked_task, tmp_path, "noop")
    oracle = _run(mock_server.url, linked_task, tmp_path, "oracle", "hist_images", {"links": "oracle"})
    drop = _run(mock_server.url, linked_task, tmp_path, "drop", "hist_images", {"links": "drop"})
    v_noop, v_or, v_dr = (_images_per_gold_step(r) for r in (noop, oracle, drop))
    assert v_noop[5] == [0, 1, 2, 3, 4, 5]
    # oracle: only the linked screenshots + the current one; dropped images come back when needed
    assert v_or[3] == [0, 3] and v_or[4] == [4] and v_or[5] == [1, 4, 5] and v_or[6] == [2, 6]
    # drop: everything except the linked screenshots
    assert v_dr[3] == [1, 2, 3] and v_dr[5] == [0, 2, 3, 5] and v_dr[4] == [0, 1, 2, 3, 4]
    for r in (oracle, drop):
        calls = pd.read_parquet(r / "calls.parquet")
        agent = calls[calls.usage_id == "agent"]
        assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()
        assert agent.unmatched_image_n.sum() == 0 and agent["seg_tokens.unmatched_text"].sum() == 0


def test_dependency_analysis_states(mock_server, linked_task, tmp_path):
    from vagent.profiling.dependency import analyze_run, summarize, to_markdown
    noop = _run(mock_server.url, linked_task, tmp_path, "noop")
    drop = _run(mock_server.url, linked_task, tmp_path, "drop", "hist_images", {"links": "drop"})
    k1 = _run(mock_server.url, linked_task, tmp_path, "k1", "hist_images", {"keep_last": 1})
    r_noop, r_drop, r_k1 = analyze_run(noop), analyze_run(drop), analyze_run(k1)
    # units are keyed by step id; their insertion order is the gold step order, so map ids to positions
    pos = {u.split("#")[1]: str(i) for i, u in enumerate(analyze_run(noop)["units"])}
    st = lambda r: {pos[u.split("#")[1]]: d["state"] for u, d in r["units"].items()}
    assert st(r_noop) == {"0": "unlinked", "1": "unlinked", "2": "unlinked", "3": "present", "4": "unlinked",
                          "5": "present", "6": "present"}
    assert {k: v for k, v in st(r_drop).items() if v != "unlinked"} == {"3": "absent", "5": "absent", "6": "absent"}
    # keep_last=1 at step 5 keeps step 4 but not step 1 -> partial; step 3 (dep 0) and 6 (dep 2) absent
    assert {k: v for k, v in st(r_k1).items() if v != "unlinked"} == {"3": "absent", "5": "partial", "6": "absent"}
    u5 = next(u for u in r_k1["units"] if pos[u.split("#")[1]] == "5")
    assert r_k1["units"][u5]["hows"] == ["absent", "full"]
    s = summarize(r_k1, r_noop)
    states = {r["state"]: r for r in s["rows"]}
    assert states["absent"]["n"] == 2 and states["absent"]["n_paired"] == 2
    assert {r["dist"] for r in s["dist_rows"]} == {"1-3", "4-10"}
    md = to_markdown([r_noop, r_k1], [summarize(r_noop), s], r_noop["run"])
    assert "selected away" in md and "| `" in md


def test_compare_groups_by_dependency_distance(mock_server, linked_task, tmp_path):
    from vagent.profiling.compare import compare
    noop = _run(mock_server.url, linked_task, tmp_path, "noop")
    oracle = _run(mock_server.url, linked_task, tmp_path, "oracle", "hist_images", {"links": "oracle"})
    res = compare([str(noop)], [str(oracle)], n_boot=200)
    dims = {(g["dimension"], g["group"]) for g in res["groups"]}
    # step 3: 3-0=3 -> 1-3; step 5: 5-1=4 -> 4-10; step 6: 6-2=4 -> 4-10; others none
    assert {("dep_distance", "none"), ("dep_distance", "1-3"), ("dep_distance", "4-10")} <= dims
    assert ("dep_relation", "entity_binding") in dims and ("dep_relation", "context_use") in dims


def test_links_config_validation():
    from vagent.memory.history_images import HistoryImagesPolicy, link_source
    with pytest.raises(ValueError):
        HistoryImagesPolicy(links="oracle", keep_last=3)
    with pytest.raises(ValueError):
        HistoryImagesPolicy(links="sometimes")
    assert [link_source(x) for x in ({"source": 3}, {"source": "4"}, {"source": "step_12"}, {"source": None},
                                     {"source": True}, {"source": 2.0})] == [3, 4, 12, None, None, 2]


def test_resolve_link_source_uses_step_index_lookup():
    from vagent.memory.history_images import resolve_link_source
    index_of = {u: i for i, u in enumerate(UUIDS)}
    # the real format: a UUID full of digits must resolve by lookup, never by parsing digits
    assert resolve_link_source({"source": UUIDS[4]}, index_of) == 4
    assert resolve_link_source({"source": "1"}, index_of) == 0          # first step's id is "1", position 0
    assert resolve_link_source({"source": "3f2e9c1a-0000-4000-8000-000000000012"}, index_of) is None  # unknown
    assert resolve_link_source({"source": "step_5"}, {}) == 5           # position-style fallback
    assert resolve_link_source({"source": None}, index_of) is None


# ---- exp B: budget-matched selection and equal-budget replacement ------------------------------------
def _n_images_last_call(run_dir):
    calls = pd.read_parquet(run_dir / "calls.parquet")
    agent = calls[calls.usage_id == "agent"].sort_values("t_start")
    return list(agent.n_images)


def _store(run_dir):
    from vagent.profiling.recorder import Recorder
    (recs,) = Recorder(run_dir).load_memory().values()
    return [((r.get("state") or {}).get("store") or {}) for r in recs]


DEPS = {3: [0], 5: [1, 4], 6: [2]}  # gold positions each step depends on (fixture)


@pytest.mark.parametrize("select", ["recent", "random"])
def test_budget_matched_to_oracle(mock_server, linked_task, tmp_path, select):
    r = _run(mock_server.url, linked_task, tmp_path, f"b_{select}", "hist_images",
             {"budget": "oracle", "select": select})
    views = _images_per_gold_step(r)
    for t, deps in DEPS.items():
        hist = [g for g in views[t] if g != t]
        assert len(hist) == len(deps), (t, views[t])          # equal-size screens: same count as the oracle set
    assert views[4] == [4]                                     # no dependency -> budget 0 -> no history image
    if select == "recent":
        assert views[5] == [3, 4, 5] and views[3] == [2, 3]
    calls = pd.read_parquet(r / "calls.parquet")
    agent = calls[calls.usage_id == "agent"]
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()


def test_drop_with_other_task_filler_keeps_full_budget(mock_server, linked_task, tmp_path):
    from tests.conftest import make_screen
    img_root = Path(linked_task["image_root"])
    for k in range(4):  # screens of other tasks: the filler pool
        make_screen(img_root / f"other_{k}.png", (10, 200, 30 * k), f"other {k}")
    noop = _run(mock_server.url, linked_task, tmp_path, "noop")
    fill = _run(mock_server.url, linked_task, tmp_path, "fill", "hist_images", {"links": "drop", "fill": "other_task"})
    assert _n_images_last_call(fill) == _n_images_last_call(noop)          # same visual budget as Full
    v = _images_per_gold_step(fill)                                         # fillers carry no gold step
    assert v[5] == [0, 2, 3, 5] and v[3] == [1, 2, 3]                       # the evidence itself is gone
    calls = pd.read_parquet(fill / "calls.parquet")
    agent = calls[calls.usage_id == "agent"]
    assert agent.unmatched_image_n.sum() == 0
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()


def test_drop_with_summary_keeps_facts_as_text(mock_server, linked_task, tmp_path):
    r = _run(mock_server.url, linked_task, tmp_path, "dsum", "hist_images", {"links": "drop", "old": "summary"})
    v = _images_per_gold_step(r)
    assert v[5] == [0, 2, 3, 5]                                              # dependency images removed ...
    calls = pd.read_parquet(r / "calls.parquet")
    assert (calls.usage_id == "condenser").sum() >= 3                        # ... and summarized (deps 0, 1, 4, 2)
    agent = calls[calls.usage_id == "agent"]
    assert agent["seg_tokens.memory_injected"].sum() > 0
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()


def test_budget_validation():
    from vagent.memory.history_images import HistoryImagesPolicy
    for bad in ({"budget": "oracle", "keep_last": 3}, {"budget": -1}, {"budget": 100, "select": "best"},
                {"fill": "other_task"}, {"links": "oracle", "fill": "other_task"}):
        with pytest.raises(ValueError):
            HistoryImagesPolicy(**bad)


def test_budget_with_summary_summarizes_the_rest(mock_server, linked_task, tmp_path):
    from vagent.core.vision import qwen_image_tokens
    from PIL import Image
    w, h = Image.open(Path(linked_task["image_root"]) / "s0.png").size
    one = qwen_image_tokens(w, h, 16, 2, 3136, 1003520)
    r = _run(mock_server.url, linked_task, tmp_path, "bsum", "hist_images",
             {"budget": one, "select": "recent", "old": "summary"})
    v = _images_per_gold_step(r)
    assert all(len([g for g in v[t] if g != t]) <= 1 for t in v)   # one history image fits the budget
    calls = pd.read_parquet(r / "calls.parquet")
    assert (calls.usage_id == "condenser").sum() >= 4                # the older ones were summarized
    agent = calls[calls.usage_id == "agent"]
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()


def test_oracle_value_keeps_soonest_needed(mock_server, linked_task, tmp_path):
    """Design check for keep-vs-re-read: with room for ONE history screen, keep the one needed again
    soonest (Belady). Fixture deps: 3<-0, 5<-1,4, 6<-2."""
    from vagent.core.vision import qwen_image_tokens
    from PIL import Image
    w, h = Image.open(Path(linked_task["image_root"]) / "s0.png").size
    one = qwen_image_tokens(w, h, 16, 2, 3136, 1003520)
    r = _run(mock_server.url, linked_task, tmp_path, "ov", "hist_images", {"budget": one, "select": "oracle_value"})
    v = _images_per_gold_step(r)
    assert v[2] == [0, 2] and v[3] == [0, 3]      # recent would show 1 / 2; screen 0 is needed at step 3
    assert v[4] == [1, 4]                         # 0 no longer needed; 1 is (step 5)
    assert v[5] == [4, 5] and v[6] == [2, 6]      # tie at step 5 between 1 and 4 -> newest
    log = [s.get("budget_last") for s in _store(r) if s.get("budget_last")]
    assert log and all(x["kept"] <= 1 for x in log)
    calls = pd.read_parquet(r / "calls.parquet")
    agent = calls[calls.usage_id == "agent"]
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()


def _one_image_tokens(linked_task):
    from vagent.core.vision import qwen_image_tokens
    from PIL import Image
    w, h = Image.open(Path(linked_task["image_root"]) / "s0.png").size
    return qwen_image_tokens(w, h, 16, 2, 3136, 1003520)


def test_batched_rewrite_evicts_rarely_and_in_one_batch(mock_server, linked_task, tmp_path):
    """Method, "when to change the context": with room for 3 history screens and low_water 1/3, the
    prompt only grows until a 4th arrives, then the 3 oldest go at once; every_step slides each step."""
    one = _one_image_tokens(linked_task)
    b = _run(mock_server.url, linked_task, tmp_path, "batched", "hist_images",
             {"budget": 3 * one, "select": "recent", "rewrite": "batched", "low_water": 0.34})
    v = _images_per_gold_step(b)
    assert v[3] == [0, 1, 2, 3]
    assert v[4] == [3, 4]                      # one eviction batch: 0, 1, 2 out together
    assert v[5] == [3, 4, 5] and v[6] == [3, 4, 5, 6]
    log = [s.get("budget_last") for s in _store(b) if s.get("budget_last")]
    assert log
    e = _run(mock_server.url, linked_task, tmp_path, "every", "hist_images", {"budget": 3 * one, "select": "recent"})
    ve = _images_per_gold_step(e)
    assert ve[4] == [1, 2, 3, 4] and ve[5] == [2, 3, 4, 5]   # sliding window: a rewrite every step
    for r in (b, e):
        calls = pd.read_parquet(r / "calls.parquet")
        agent = calls[calls.usage_id == "agent"]
        assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()


def test_online_value_scores():
    from types import SimpleNamespace
    from vagent.core.types import Segment
    from vagent.memory.history_images import HistoryImagesPolicy
    p = HistoryImagesPolicy(budget=100, select="value")
    p.env = SimpleNamespace(episode_id="e")
    # a: page 3 viewed; b: page 5 viewed; c: a crop of page 3 (another file, same page); d: page 7
    items = [("a", 10), ("b", 10), ("c", 10), ("d", 10)]               # oldest first
    page = {"a": 3, "b": 5, "c": 3, "d": 7}
    path_of = {k: f"/x/{k}.png" for k in "abcd"}
    by_path = {path_of[k]: Segment(id=k, kind="obs_image", step=0, image_path=path_of[k],
                                   meta={"page": page[k], "doc_id": "D"}) for k in "abcd"}
    s = p._online_values(items, path_of, by_path)
    assert s["a"] > s["b"]           # the agent came back to page 3 (the crop): worth more than page 5
    assert s["d"] > s["c"]           # otherwise newer is worth more
    assert p._select_within_budget(items, 30, s) == {"a", "c", "d"}    # value: the unrevisited page goes
    p.select = "recent"
    assert p._select_within_budget(items, 30) == {"b", "c", "d"}      # recency would drop page 3's full view


def test_rewrite_validation():
    from vagent.memory.history_images import HistoryImagesPolicy
    for bad in ({"budget": "oracle", "rewrite": "batched"}, {"budget": 100, "rewrite": "sometimes"},
                {"budget": 100, "rewrite": "batched", "select": "random"}, {"budget": 100, "low_water": 2}):
        with pytest.raises(ValueError):
            HistoryImagesPolicy(**bad)
