"""Memory state / operation log (memory/<episode>.jsonl): unit tests for MemoryLog + end-to-end on real policies."""
from __future__ import annotations

import json

import pytest

from tests.conftest import base_cfg
from vagent.core.types import Kind, Segment
from vagent.memory.base import ContextPolicy
from vagent.memory.log import MemoryLog, expand_records
from vagent.profiling.ledger import LedgerResult
from vagent.profiling.registry import SegmentRegistry
from vagent.runner import run


# ---- unit --------------------------------------------------------------------------------------
class _Env:
    def __init__(self):
        self.registry = SegmentRegistry("ep")


class _Toy(ContextPolicy):
    name = "toy"
    implicit_evict_reason = "toy_window"

    def __init__(self, env):
        super().__init__(env)
        self.ids: set[str] = set()

    def build(self, state, budget):
        return []

    def expected_contents(self):
        return set(self.ids)


def _led(detail: dict, flags=()):
    return LedgerResult(seg_tokens={"obs_current_image": sum(d["tokens"] for d in detail.values())}, total=0,
                        n_images=0, n_messages=0, unmatched_image_n=0, resized_image_n=0, unmatched_text_tokens=0,
                        harness_injected_tokens=0, matched_ids=list(detail), image_details=[], seg_detail=detail,
                        flags=list(flags))


def _seg(env, sid, step, text="hello world payload", kind=Kind.OBS_TEXT, **meta):
    return env.registry.register(Segment(id=sid, kind=kind, step=step, text=text, meta=meta))


def test_implicit_add_evict_and_tokens():
    env = _Env()
    pol, log = _Toy(env), MemoryLog("ep", "toy", mode="full")
    a, b, c = (_seg(env, x, i, page=i) for i, x in enumerate("abc"))
    pol.ids = {"a", "b"}
    r1 = log.build(call_id="c1", step=1, row={"prompt_tokens": 30}, view=pol.memory_view(),
                   led=_led({"a": {"tokens": 10, "category": "hist_text_obs"}, "b": {"tokens": 12, "category": "obs_current_text"}}),
                   registry=env.registry)
    assert [o["op"] for o in r1["ops"]] == ["add"] and r1["ops"][0]["new_ids"] == ["a", "b"]
    assert r1["ops"][0]["tokens"] == 22 and r1["state"]["tokens_in_prompt"] == 22
    assert {it["id"]: it["meta"].get("page") for it in r1["state"]["items"]} == {"a": 0, "b": 1}

    pol.ids = {"b", "c"}   # a evicted by the policy's window, c is new
    r2 = log.build(call_id="c2", step=2, row={}, view=pol.memory_view(),
                   led=_led({"b": {"tokens": 12, "category": "hist_text_obs"}, "c": {"tokens": 7, "category": "obs_current_text"}}),
                   registry=env.registry)
    ops = {o["op"]: o for o in r2["ops"]}
    assert ops["evict"]["seg_ids"] == ["a"] and ops["evict"]["tokens"] == 10 and ops["evict"]["reason"] == "toy_window"
    assert ops["add"]["new_ids"] == ["c"] and ops["add"]["tokens"] == 7 and all(o["implicit"] for o in r2["ops"])
    assert log.summary() == {"n_records": 2, "n_ops": 3, "n_evicted_segments": 1}


def test_explicit_summarize_suppresses_implicit_ops():
    env = _Env()
    pol, log = _Toy(env), MemoryLog("ep", "toy", mode="full")
    for i, x in enumerate("abs"):
        _seg(env, x, i)
    pol.ids = {"a", "b"}
    log.build(call_id="c1", step=1, row={}, view=pol.memory_view(),
              led=_led({"a": {"tokens": 10, "category": "x"}, "b": {"tokens": 12, "category": "x"}}), registry=env.registry)
    # policy replaces a,b by a summary s and logs it (with the aux LLM call that produced it)
    pol.record_op("summarize", ["a", "b"], new_ids=["s"], reason="budget", aux_call_ids=["aux1"])
    pol.ids = {"s"}
    r = log.build(call_id="c2", step=2, row={}, view=pol.memory_view(),
                  led=_led({"s": {"tokens": 5, "category": "memory_injected"}}), registry=env.registry)
    assert [o["op"] for o in r["ops"]] == ["summarize"]           # no duplicate implicit add/evict
    op = r["ops"][0]
    assert op["aux_call_ids"] == ["aux1"] and op["tokens_before"] == 22 and op["tokens"] == 5 and not op["implicit"]
    assert pol.pop_ops() == []                                    # drained


def test_expected_vs_prompt_disagreement_is_visible():
    env = _Env()
    pol, log = _Toy(env), MemoryLog("ep", "toy", mode="full")
    for i, x in enumerate("ab"):
        _seg(env, x, i)
    pol.ids = {"a"}
    r = log.build(call_id="c1", step=1, row={}, view=pol.memory_view(),
                  led=_led({"b": {"tokens": 9, "category": "hist_text_obs"}}), registry=env.registry)
    by = {it["id"]: it for it in r["state"]["items"]}
    assert by["a"]["expected"] and not by["a"]["in_prompt"]          # promised, not delivered
    assert not by["b"]["expected"] and by["b"]["in_prompt"]          # delivered, not promised


def test_bad_op_name_rejected():
    with pytest.raises(ValueError):
        _Toy(_Env()).record_op("delete")


# ---- end to end --------------------------------------------------------------------------------
def _memory(run_dir):
    out = {}
    for p in (run_dir / "memory").glob("*.jsonl"):
        out[p.stem] = expand_records([json.loads(l) for l in open(p)])
    return out


def _calls(run_dir):
    rows = [json.loads(l) for l in open(run_dir / "calls.jsonl")]
    return {r["call_id"]: r for r in rows if r["usage_id"] == "agent"}


@pytest.mark.parametrize("backend,mode", [("minimal", "full"), ("minimal", "delta"), ("openhands", "delta")])
def test_noop_full_history_logged(mock_server, mmlb_data, tmp_path, backend, mode):
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    run_dir = run(base_cfg(mock_server.url, ds, tmp_path, backend=backend, policy="noop", tool_mode="native",
                           profiling={"memory_log": mode}))
    mem, calls = _memory(run_dir), _calls(run_dir)
    assert len(mem) == 3
    assert sum(len(v) for v in mem.values()) == len(calls)          # exactly one record per agent call
    for recs in mem.values():
        steps = [r["step"] for r in recs]
        assert steps == sorted(steps)
        for r in recs:
            row = calls[r["call_id"]]
            assert r["prompt"]["prompt_tokens"] == row["prompt_tokens"]
            items = r["state"]["items"]
            assert all(it["expected"] and it["in_prompt"] for it in items), r["check"]   # NoOp: nothing dropped
            assert not any(o["op"] == "evict" for o in r["ops"])
            # per-segment tokens are consistent with the ledger's per-category totals
            by_cat: dict[str, int] = {}
            for it in items:
                by_cat[it["category"]] = by_cat.get(it["category"], 0) + it["tokens"]
            for cat, n in by_cat.items():
                assert n == r["prompt"]["by_category"].get(cat, 0), (cat, n, r["prompt"]["by_category"])
        # context only grows; adds account for the growth of the in-prompt segment set
        n_items = [r["state"]["n_items"] for r in recs]
        assert n_items == sorted(n_items) and n_items[-1] > n_items[0]
        added = {i for r in recs for o in r["ops"] if o["op"] == "add" for i in o["new_ids"]}
        assert added == {it["id"] for it in recs[-1]["state"]["items"]}
    for p in (run_dir / "episodes").glob("*.json"):
        e = json.load(open(p))
        assert e["extra"]["memory_log"]["n_records"] == len(mem[p.stem])


def test_official_v1_window_evictions_are_logged(mock_server, androtmem_data, tmp_path):
    ds = {"name": "androtmem", "protocol": "official", **androtmem_data}
    run_dir = run(base_cfg(mock_server.url, ds, tmp_path, backend="minimal", policy="androtmem_official",
                           tool_mode="text"))
    mem = _memory(run_dir)
    assert len(mem) == 2
    for recs in mem.values():
        for i, r in enumerate(recs):
            items = r["state"]["items"]
            assert len(items) == 3 and all(it["in_prompt"] for it in items)        # task + screenshot + history text
            kinds = sorted(it["kind"] for it in items)
            assert kinds == sorted([Kind.TASK, Kind.OBS_IMAGE, Kind.MEMORY])
            hist = next(it for it in items if it["kind"] == Kind.MEMORY)
            assert hist["preview"].startswith("Action History")
            if i > 0:
                ev = [o for o in r["ops"] if o["op"] == "evict"]
                assert ev and ev[0]["reason"] == "last_k_window" and ev[0]["tokens"] > 0   # old screenshot dropped
    # per-step memory tokens in the log match calls.jsonl's memory_injected column
    calls = _calls(run_dir)
    for recs in mem.values():
        for r in recs:
            assert r["prompt"]["by_category"].get("memory_injected", 0) == calls[r["call_id"]]["seg_tokens.memory_injected"]


def test_memory_log_can_be_disabled(mock_server, mmlb_data, tmp_path):
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    run_dir = run(base_cfg(mock_server.url, ds, tmp_path, backend="minimal", policy="noop",
                           profiling={"memory_log": False}))
    assert not (run_dir / "memory").exists()


# ---- delta mode ---------------------------------------------------------------------------------
def _fields(rec):
    return {it["id"]: (it["kind"], it["step"], it["expected"], it["in_prompt"], it["tokens"], it["category"])
            for it in rec["state"]["items"]}


def _synthetic(mode, n_steps=60, keyframe=50, window=None):
    """NoOp-like growth: each step adds one tool-result text; optional sliding window."""
    env = _Env()
    pol, log = _Toy(env), MemoryLog("ep", "toy", mode=mode, keyframe_every=keyframe)
    recs, detail_now = [], {}
    for t in range(n_steps):
        _seg(env, f"txt{t}", t, text=f"Action recorded for step {t}.", tool_result=True)
        pol.ids |= {f"txt{t}"}
        if window:
            pol.ids = {x for x in pol.ids if int(x[3:]) > t - window}
        detail = {x: {"tokens": 12, "category": "obs_current_text" if x == f"txt{t}" else "hist_tool_result"}
                  for x in pol.ids}
        recs.append(log.build(call_id=f"c{t}", step=t, row={}, view=pol.memory_view(), led=_led(detail),
                              registry=env.registry))
    return recs


def test_delta_replays_to_exactly_the_full_log():
    full, delta = _synthetic("full", window=8), _synthetic("delta", window=8, keyframe=7)
    assert delta[1]["state"]["items"] is None and delta[1]["state"]["delta"]["added"]   # really a delta
    assert delta[7]["state"]["items"] is not None                                        # keyframe
    ef, ed = expand_records(full), expand_records(delta)
    assert [_fields(r) for r in ef] == [_fields(r) for r in ed]
    assert [r["ops"] for r in full] == [r["ops"] for r in delta]                          # ops are never abbreviated
    assert all("delta" not in r["state"] for r in ed)


def test_delta_detects_a_changed_item():
    env = _Env()
    pol, log = _Toy(env), MemoryLog("ep", "toy", mode="delta")
    _seg(env, "a", 0)
    pol.ids = {"a"}
    log.build(call_id="c0", step=0, row={}, view=pol.memory_view(), led=_led({"a": {"tokens": 10, "category": "x"}}),
              registry=env.registry)
    # same segment, but now the policy promises it and the request no longer contains it
    r = log.build(call_id="c1", step=1, row={}, view=pol.memory_view(), led=_led({}), registry=env.registry)
    ch = r["state"]["delta"]["changed"]
    assert ch == [{"id": "a", "expected": True, "in_prompt": False, "tokens": 10}]


def test_delta_is_linear_full_is_quadratic():
    sizes = {}
    for mode in ("full", "delta"):
        for n in (30, 60):
            sizes[(mode, n)] = sum(len(json.dumps(r)) for r in _synthetic(mode, n_steps=n, keyframe=10_000))
    growth_full = sizes[("full", 60)] / sizes[("full", 30)]
    growth_delta = sizes[("delta", 60)] / sizes[("delta", 30)]
    assert growth_full > 3.2 and growth_delta < 2.4, sizes            # ~4x vs ~2x when the task length doubles
    assert sizes[("delta", 60)] * 5 < sizes[("full", 60)], sizes


def test_delta_end_to_end_matches_full(mock_server, mmlb_data, tmp_path):
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    got = {}
    for mode in ("full", "delta"):
        rd = run(base_cfg(mock_server.url, ds, tmp_path, backend="minimal", policy="noop", name=f"m_{mode}",
                          profiling={"memory_log": mode}))
        got[mode] = {k: [_fields(r) for r in v] for k, v in _memory(rd).items()}
        got[mode + "_bytes"] = sum(p.stat().st_size for p in (rd / "memory").glob("*.jsonl"))
    assert got["full"] == got["delta"]
    assert got["delta_bytes"] < got["full_bytes"]


def test_bad_mode_rejected():
    with pytest.raises(ValueError):
        MemoryLog("ep", "toy", mode="sparse")
