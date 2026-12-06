"""Step probes (vagent.eval.probe) and the hist_images `recall` tool, end to end on the mock vLLM."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from tests.conftest import base_cfg
from vagent.runner import run
from vagent.profiling.recorder import load_request


def _load(run_dir):
    scores = json.load(open(run_dir / "scores.json"))
    calls = pd.read_parquet(run_dir / "calls.parquet")
    eps = {e["sample_id"]: e for e in (json.load(open(p)) for p in (run_dir / "episodes").glob("*.json"))}
    return scores, calls, eps


def _requests(run_dir, calls):
    out = {}
    for _, r in calls.sort_values("t_start").iterrows():
        out.setdefault(r.episode_id, []).append(load_request(run_dir, r.call_id))
    return out


def _tool_calls(req: dict) -> list[tuple[str, dict]]:
    return [(tc["function"]["name"], json.loads(tc["function"]["arguments"]))
            for m in req["messages"] if m["role"] == "assistant" for tc in (m.get("tool_calls") or [])]


# ---- teacher forcing (AndroTMem) -----------------------------------------------------------------
def test_teacher_forcing_history_is_gold(mock_server, androtmem_data, tmp_path):
    ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="noop", probe={"mode": "teacher"})
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["n_failed"] == 0
    assert all(e["terminated_by"] == "env_done" for e in eps.values())
    # scored on the model's own predictions: same numbers as the free-running test (mock taps 500,500)
    assert scores["metrics"]["n_steps"] == 9
    assert scores["metrics"]["ams"] == pytest.approx(7 / 9)
    agent = calls[calls.usage_id == "agent"]
    assert (agent.probe == "forced").all() and len(agent) == 9
    assert sum(e["extra"]["probe"]["n_forced"] for e in eps.values()) == 9
    # the history the model sees holds the gold actions (pixel 270,585 on 540x1170 -> rel1000 501,500)
    reqs = _requests(run_dir, agent)
    last = reqs["androtmem__T1"][-1]["request"]
    hist = _tool_calls(last)
    assert hist[:4] == [("act", {"action": "tap", "x": 501, "y": 500})] * 4
    # the model's own reply is what was recorded as the response
    assert json.loads(reqs["androtmem__T1"][0]["response"]["choices"][0]["message"]["tool_calls"][0]
                      ["function"]["arguments"]) == {"action": "tap", "x": 500, "y": 500}
    # the ledger still accounts for every prompt
    assert agent.unmatched_image_n.sum() == 0
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any()


def test_teacher_forcing_survives_malformed_replies(androtmem_data, tmp_path):
    from tests.conftest import free_port
    from tests.mock_vllm import MockServer
    with MockServer(free_port()) as srv:
        ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
        cfg = base_cfg(srv.url, ds, tmp_path, backend="openhands", policy="noop", probe={"mode": "teacher"},
                       serve={"served_model_name": "mock-textonly"})
        run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    # a text-only model never produces an act call: every step is an ERROR, the trajectory still ends
    assert all(e["terminated_by"] == "env_done" for e in eps.values()), [e.get("error") for e in eps.values()]
    assert scores["metrics"]["ams"] == 0.0 and scores["metrics"]["n_steps"] == 9
    assert sum(e["extra"]["probe"]["n_format_error"] for e in eps.values()) == 9


def test_teacher_forcing_last_step_only(mock_server, androtmem_data, tmp_path):
    ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="noop",
                   probe={"mode": "teacher", "steps": "last"})
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["n_failed"] == 0
    assert all(e["terminated_by"] == "env_done" for e in eps.values())
    agent = calls[calls.usage_id == "agent"]
    assert len(agent) == 9
    for _eid, g in agent.groupby("episode_id"):
        # every step but the last is the gold action without a model call; the last one is the model's
        g = g.sort_values("t_start")
        assert list(g.probe) == ["replayed"] * (len(g) - 1) + ["forced"]
        assert g.prompt_tokens.iloc[:-1].isna().all() and g.prompt_tokens.iloc[-1] > 0
    assert sum(e["extra"]["probe"]["n_forced"] for e in eps.values()) == len(eps)
    assert sum(e["extra"]["probe"]["n_canned"] for e in eps.values()) == 9 - len(eps)
    # earlier steps score as gold (recorded as the prediction); the last step is the mock's tap 500,500
    assert scores["metrics"]["n_steps"] == 9
    assert scores["metrics"]["ams"] >= 7 / 9


def test_gold_act_args_bbox_fallback(androtmem_data, tmp_path):
    from vagent.core.action_space import CoordinateMapper
    from vagent.envs.replay_env import ReplayEnv
    from vagent.profiling.registry import SegmentRegistry
    task = json.loads(Path(androtmem_data["gt_file"]).read_text().splitlines()[0])
    task["steps"][0]["actionForm"] = {"action": "tap", "bbox": [200, 520, 340, 650]}  # no x/y
    task["steps"][1]["actionForm"] = {"action": "text", "value": "hello", "x": "", "y": ""}
    env = ReplayEnv("e", SegmentRegistry("e"), tmp_path / "m", task, androtmem_data["image_root"],
                    CoordinateMapper())
    env.reset()
    assert env.gold_act_args() == {"action": "tap", "x": 501, "y": 500}
    assert env.gold_act_args(task["steps"][1]) == {"action": "text", "value": "hello"}
    assert env.gold_act_args(task["steps"][-1]) == {"action": "FINISH"}


# ---- prefix replay (docs) ------------------------------------------------------------------------
def _mmlb(mmlb_data, tmp_path):
    return {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
            "extractor": {"mode": "none"}}


def _norm(req: dict, run_dir: Path) -> str:
    s = json.dumps(req["messages"], sort_keys=True)
    s = s.replace(str(run_dir.resolve()), "<RUN>")
    return re.sub(r'"id": "[^"]*"', '"id": "<ID>"', s)


def test_prefix_replay_reproduces_source_prompts(mock_server, mmlb_data, tmp_path):
    src = run(base_cfg(mock_server.url, _mmlb(mmlb_data, tmp_path), tmp_path, backend="openhands",
                       policy="noop", name="src"))
    s_scores, s_calls, s_eps = _load(src)
    cfg = base_cfg(mock_server.url, _mmlb(mmlb_data, tmp_path), tmp_path, backend="openhands", policy="noop",
                   name="probe", probe={"mode": "replay_prefix", "source_run": str(src)})
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["n_failed"] == 0
    agent, s_agent = calls[calls.usage_id == "agent"], s_calls[s_calls.usage_id == "agent"]
    assert len(agent) == len(s_agent)
    for eid, g in agent.groupby("episode_id"):
        # all but the answering call are replayed (no model call, no usage); the last one is real
        g = g.sort_values("t_start")
        assert list(g.probe) == ["replayed"] * (len(g) - 1) + ["model"]
        assert g.prompt_tokens.iloc[:-1].isna().all() and g.prompt_tokens.iloc[-1] > 0
    for sid, e in eps.items():
        p = e["extra"]["probe"]
        assert p["answered"] and p["n_model_calls"] == 1 and e["prediction"] == s_eps[sid]["prediction"]
    # summary.json copes with replayed calls (no usage): only the real calls count as computed
    summ = json.load(open(run_dir / "summary.json"))
    assert summ["accuracy"]
    # NoOp on the replayed history sends exactly the prompts the source run sent
    a, b = _requests(run_dir, agent), _requests(src, s_agent)
    for eid in a:
        assert [_norm(r["request"], run_dir) for r in a[eid]] == [_norm(r["request"], src) for r in b[eid]]


def test_prefix_replay_with_condenser_changes_only_the_view(mock_server, mmlb_data, tmp_path):
    src = run(base_cfg(mock_server.url, _mmlb(mmlb_data, tmp_path), tmp_path, backend="openhands",
                       policy="noop", name="src"))
    cfg = base_cfg(mock_server.url, _mmlb(mmlb_data, tmp_path), tmp_path, backend="openhands",
                   policy="hist_images", policy_cfg={"keep_last": 0}, name="probe_text",
                   probe={"mode": "replay_prefix", "source_run": str(src)})
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    agent = calls[calls.usage_id == "agent"]
    s_agent = pd.read_parquet(src / "calls.parquet").query("usage_id == 'agent'")
    last = agent.sort_values("t_start").groupby("episode_id").tail(1).set_index("episode_id")
    s_last = s_agent.sort_values("t_start").groupby("episode_id").tail(1).set_index("episode_id")
    assert (last.n_images <= 1).all() and (s_last.n_images > 1).all()  # only the current observation left
    # the replayed tool calls are the source's: identical action history
    a, b = _requests(run_dir, agent), _requests(src, s_agent)
    for eid in a:
        assert _tool_calls(a[eid][-1]["request"]) == _tool_calls(b[eid][-1]["request"])
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any()


def test_prefix_replay_rejects_unfinished_source(mmlb_data, tmp_path):
    from tests.conftest import free_port
    from tests.mock_vllm import MockServer
    with MockServer(free_port()) as srv:
        # a source that never answers (text-only replies -> format_error; since 2026-10-21 a source that hits
        # max_steps is asked once for its answer and so does end with `finish`)
        src = run(base_cfg(srv.url, _mmlb(mmlb_data, tmp_path), tmp_path, backend="openhands", policy="noop",
                           name="src", max_steps=2, subset={"limit": 1},
                           serve={"served_model_name": "mock-textonly"}))
        run_dir = run(base_cfg(srv.url, _mmlb(mmlb_data, tmp_path), tmp_path, backend="openhands", policy="noop",
                               name="probe", subset={"limit": 1},
                               probe={"mode": "replay_prefix", "source_run": str(src)}))
    (e,) = [json.load(open(p)) for p in (run_dir / "episodes").glob("*.json")]
    assert not (run_dir / "calls.parquet").exists()  # no model call was made
    assert e["status"] == "failed" and "did not end with a `finish` call" in e["error"]


def test_prefix_replay_closes_when_model_wants_more(mmlb_data, tmp_path):
    """The source answered, but on the probe call the model asks for another tool: recorded, then closed."""
    from vagent.eval.probe import PrefixReplayScript

    def resp(name, args):
        return {"choices": [{"message": {"role": "assistant", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}

    sc = PrefixReplayScript([resp("view_pages", {"pages": [1]}), resp("finish", {"answer": "42"})])
    assert sc.before({}) is not None                      # replayed
    assert sc.before({}) is None                          # real call
    sc.after({}, resp("view_pages", {"pages": [2]}))      # the model wants to look again
    closing = sc.before({})
    assert closing["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "finish"
    st = sc.summary()
    assert st["wanted_tool"] == "view_pages" and not st["answered"] and st["closed_without_answer"]


# ---- recall ------------------------------------------------------------------------------------
def test_recall_tool_end_to_end(androtmem_data, tmp_path):
    from tests.conftest import free_port
    from tests.mock_vllm import MockServer
    with MockServer(free_port()) as srv:
        ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
        cfg = base_cfg(srv.url, ds, tmp_path, backend="openhands", policy="hist_images",
                       policy_cfg={"keep_last": 1, "recall": True}, serve={"served_model_name": "mock-recall"})
        run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["n_failed"] == 0
    assert all(e["terminated_by"] == "env_done" for e in eps.values())
    # recall does not consume a gold step: every gold step still gets exactly one act
    assert scores["metrics"]["n_steps"] == 9 and scores["metrics"]["ams"] == pytest.approx(7 / 9)
    assert all(sum(1 for s in e["steps"] if s["tool"] == "recall") == 1 for e in eps.values())
    agent = calls[calls.usage_id == "agent"]
    reqs = _requests(run_dir, agent)
    for eid, rs in reqs.items():
        tools = {t["function"]["name"] for t in rs[0]["request"]["tools"]}
        assert {"act", "recall"} <= tools
        # the numbered note replaces the dropped image; the recalled copy is appended at the end
        i = next(i for i, r in enumerate(rs) if ("recall", {"id": 0}) in _tool_calls(r["request"]))
        text = json.dumps(rs[i]["request"]["messages"])
        assert "(id=0); call `recall` with id=0" in text and "[recalled screenshot id=0]" in text
        # append-only: the request after the recall extends the one before it (same prefix)
        before, after = rs[i - 1]["request"]["messages"], rs[i]["request"]["messages"]
        assert after[:len(before)] == before
    # ledger: notes are memory segments, recalled copies are matched images; nothing unclassified
    assert agent["seg_tokens.unmatched_text"].sum() == 0, agent.flags.tolist()
    assert agent.unmatched_image_n.sum() == 0
    assert agent["seg_tokens.memory_injected"].sum() > 0
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent.flags.tolist()
    mem = [json.loads(l) for p in (run_dir / "memory").glob("*.jsonl") for l in open(p)]
    assert any(op.get("op") == "retrieve" for r in mem for op in (r.get("ops") or r.get("explicit_ops") or []))


def test_recall_under_teacher_forcing_passes_through(androtmem_data, tmp_path):
    from tests.conftest import free_port
    from tests.mock_vllm import MockServer
    with MockServer(free_port()) as srv:
        ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
        cfg = base_cfg(srv.url, ds, tmp_path, backend="openhands", policy="hist_images",
                       policy_cfg={"keep_last": 1, "recall": True}, serve={"served_model_name": "mock-recall"},
                       probe={"mode": "teacher"})
        run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["metrics"]["n_steps"] == 9
    for e in eps.values():
        p = e["extra"]["probe"]
        assert p["n_passthrough"] == 1 and p["passthrough_tools"] == {"recall": 1} and p["n_forced"] == len(
            [s for s in e["steps"] if s["tool"] == "act"])


def test_recall_unknown_id_is_an_error(androtmem_data, tmp_path):
    from vagent.core.action_space import CoordinateMapper
    from vagent.core.types import ToolCall
    from vagent.envs.replay_env import ReplayEnv
    from vagent.memory.history_images import HistoryImagesPolicy
    from vagent.profiling.registry import SegmentRegistry
    task = json.loads(Path(androtmem_data["gt_file"]).read_text().splitlines()[0])
    env = ReplayEnv("e", SegmentRegistry("e"), tmp_path / "m", task, androtmem_data["image_root"], CoordinateMapper())
    pol = HistoryImagesPolicy(env=env, keep_last=1, recall=True)
    env.extra_tools = pol.tools()
    env.reset()
    assert [t.name for t in env.all_tools()] == ["act", "recall"]
    obs = env.execute(ToolCall("recall", {"id": 99}))
    assert obs.is_error
    obs = env.execute(ToolCall("recall", {"id": 0}))
    assert not obs.is_error and len(obs.images) == 1
    assert obs.images[0].meta["recalled_from"] and obs.images[0].image_path.startswith(str((tmp_path / "m").resolve()))
    assert env.cursor == 0  # recall never advances the gold trajectory
    assert HistoryImagesPolicy(env=env, keep_last=1).tools() == []
