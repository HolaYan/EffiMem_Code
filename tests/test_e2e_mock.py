"""End-to-end: runner -> backend -> env -> egress proxy -> mock vLLM, on every P0 path."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from tests.conftest import base_cfg
from vagent.runner import run
from vagent.profiling.recorder import load_request, iter_requests


def _load(run_dir):
    scores = json.load(open(run_dir / "scores.json"))
    calls = pd.read_parquet(run_dir / "calls.parquet")
    eps = [json.load(open(p)) for p in (run_dir / "episodes").glob("*.json")]
    return scores, calls, eps


@pytest.mark.parametrize("backend", ["openhands", "minimal"])
def test_mmlb_agentic(mock_server, mmlb_data, tmp_path, backend):
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend=backend, policy="noop", tool_mode="native")
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["n_episodes"] == 3 and scores["n_failed"] == 0
    assert all(e["terminated_by"] == "finish" for e in eps), [e["terminated_by"] for e in eps]
    assert all(e["prediction"] == "42" for e in eps)
    assert scores["metrics"]["n"] == 3
    agent = calls[calls.usage_id == "agent"]
    # ledger totals agree with the (mock) server's prompt_tokens
    assert agent.ledger_error.max() < 0.01, agent[["ledger_error", "flags"]]
    # every image matched by ID (file:// path), nothing unmatched
    assert agent.unmatched_image_n.sum() == 0
    assert agent["seg_tokens.unmatched_text"].sum() == 0, agent["flags"].tolist()
    assert (agent.image_match.fillna("").str.contains("pixel|phash") == False).all()
    # NoOp: everything the env emitted is in the prompt
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any()
    # history grows: later calls contain historical images
    assert agent["seg_tokens.hist_image"].max() > 0
    # prefix cache is reported and hits on later turns
    assert scores["health"]["cached_tokens_reported"] and scores["health"]["prefix_cache_hit_rate"] > 0
    if backend == "openhands":
        # the SDK's own image wrapper text is classified as harness overhead, not unmatched
        assert agent["seg_tokens.harness_injected"].sum() > 0
    # sampling enforced by the proxy even though the SDK drops temperature=0
    req = next(iter_requests(run_dir))["request"]
    assert req["temperature"] == 0.0 and "prompt_cache_key" not in req
    # raw score is always reported; without an extractor it equals the main score
    assert scores["metrics"]["acc_raw"] == scores["metrics"]["acc"]
    # summary.json is written after scoring: CIs, cache attribution (NoOp = append-only), KV
    summ = json.load(open(run_dir / "summary.json"))
    assert summ["accuracy"]["acc_raw"]["value"] == pytest.approx(scores["metrics"]["acc"])
    assert summ["cache"]["n_calls"]["rewrite"] == 0 and summ["cache"]["requests_available"]
    assert summ["kv"]["per_episode_peak_tokens"]["max"] > 0
    assert summ["doc_page_views"]["page_views"] > 0
    # image redundancy runs on the run's own media files
    from vagent.profiling.image_redundancy import analyze_run
    red = analyze_run(run_dir)["summary"]
    assert red["missing_files"] == 0 and red["n_images"] > 0


def test_mmlb_all_pages_reference(mock_server, mmlb_data, tmp_path):
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "proxy"}}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="minimal", policy="doc_all_pages", tool_mode="text",
                   max_steps=1, policy_cfg={"max_pages": 4})
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["n_failed"] == 0
    # text reply without a tool call -> one format error then max_steps (1 call)
    assert set(calls.usage_id) == {"agent", "eval_extractor"}
    agent = calls[calls.usage_id == "agent"]
    assert (agent.n_images == 4).all()


@pytest.mark.parametrize("backend", ["openhands", "minimal"])
def test_androtmem_agent(mock_server, androtmem_data, tmp_path, backend):
    ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend=backend, policy="noop", tool_mode="native")
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["n_failed"] == 0
    assert all(e["terminated_by"] == "env_done" for e in eps), [(e["terminated_by"], e.get("error")) for e in eps]
    m = scores["metrics"]
    assert m["n_tasks"] == 2 and m["n_steps"] == 9
    # the mock always taps (500,500) -> pixel (270,584): inside the gold bbox for all non-final steps
    assert m["ams"] == pytest.approx(7 / 9)
    assert m["tcr"] == 0.0  # final FINISH step never matched
    agent = calls[calls.usage_id == "agent"]
    assert agent.unmatched_image_n.sum() == 0
    assert agent.resized_image_n.sum() == 0
    # identical consecutive screens (task T1) are still assigned by ID/order
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any()


def test_androtmem_official(mock_server, androtmem_data, tmp_path):
    ds = {"name": "androtmem", "protocol": "official", **androtmem_data}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="minimal", policy="androtmem_official", tool_mode="text")
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["n_failed"] == 0
    assert scores["metrics"]["ams"] == pytest.approx(7 / 9)
    assert (run_dir / "androtmem_official_report.txt").read_text().count("AMS") >= 1
    agent = calls[calls.usage_id == "agent"]
    assert (agent.n_images == 1).all()  # official v1: only the current screenshot
    assert agent["seg_tokens.memory_injected"].gt(0).all()
    assert agent["seg_tokens.unmatched_text"].sum() == 0, agent["flags"].tolist()
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any()


def test_context_overflow_is_recorded_not_truncated(mmlb_data, tmp_path):
    from tests.conftest import free_port
    from tests.mock_vllm import MockServer
    with MockServer(free_port(), max_model_len=2500) as srv:
        ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
              "extractor": {"mode": "none"}}
        cfg = base_cfg(srv.url, ds, tmp_path, backend="minimal", policy="noop")
        run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert all(e["terminated_by"] == "context_overflow" for e in eps)
    assert scores["health"]["context_overflow_rate"] == 1.0


def test_format_errors_terminate(mmlb_data, tmp_path):
    from tests.conftest import free_port
    from tests.mock_vllm import MockServer
    with MockServer(free_port()) as srv:
        ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
              "extractor": {"mode": "none"}}
        for backend in ("minimal", "openhands"):
            cfg = base_cfg(srv.url, ds, tmp_path, backend=backend, policy="noop", subset={"limit": 1},
                           serve={"served_model_name": "mock-textonly"}, name=f"fmt_{backend}")
            run_dir = run(cfg)
            scores, calls, eps = _load(run_dir)
            assert eps[0]["terminated_by"] == "format_error", (backend, eps[0])
            assert eps[0]["n_format_errors"] == 3


def test_resume_skips_done(mock_server, mmlb_data, tmp_path):
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="minimal", policy="noop")
    run_dir = run(cfg)
    n_calls = len(pd.read_parquet(run_dir / "calls.parquet"))
    m1 = json.load(open(run_dir / "manifest.json"))
    assert m1["kv_cache"][0]["kv_capacity_tokens"] == 16 * 1000
    sm1 = pd.read_parquet(run_dir / "server_metrics.parquet")
    assert set(sm1["session"]) == {0}
    run_dir2 = run(cfg, resume=run_dir.name)
    assert run_dir2 == run_dir
    assert len(pd.read_parquet(run_dir / "calls.parquet")) == n_calls
    # resume keeps the first session's server metrics and appends its own (session 1)
    sm2 = pd.read_parquet(run_dir / "server_metrics.parquet")
    assert len(sm2) > len(sm1) and set(sm2["session"]) == {0, 1}
    assert sm2[sm2["session"] == 0]["t"].tolist() == sm1["t"].tolist()
    m2 = json.load(open(run_dir / "manifest.json"))
    assert m2["started_at"] == m1["started_at"]
    assert m2["resumed_sessions"][0]["kv_cache"][0]["kv_capacity_tokens"] == 16 * 1000


def test_analyze_produces_figures(mock_server, androtmem_data, tmp_path):
    from vagent.profiling import analyze
    ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    run_dir = run(base_cfg(mock_server.url, ds, tmp_path, backend="minimal"))
    out = tmp_path / "figs"
    analyze.main([str(run_dir), "--out", str(out)])
    for f in ("fig1_tokens_per_step", "fig2_category_share", "fig3_cache_hit", "fig5_linked_steps", "fig6_cost"):
        assert (out / f"{f}.png").exists() and (out / f"{f}.csv").exists()


def _user_texts_by_episode(run_dir, calls):
    """episode -> the user-message text of each agent request, in call order."""
    out = {}
    agent = calls[calls.usage_id == "agent"].sort_values("t_start")
    for ep, g in agent.groupby("episode_id"):
        texts = []
        for cid in g.call_id:
            req = load_request(run_dir, cid)["request"]
            texts.append(" ".join(p.get("text", "") for m in req["messages"] if m["role"] == "user"
                                  for p in (m["content"] if isinstance(m["content"], list) else [{"text": m["content"]}])))
        out[ep] = texts
    return out


@pytest.mark.parametrize("cap", [None, 2])
def test_androtmem_official_v3_accumulates_milestones(mock_server, androtmem_data, tmp_path, cap):
    """Official v3 (released ASM): the context carries the anchors the model emitted at earlier steps."""
    ds = {"name": "androtmem", "protocol": "official", **androtmem_data}
    pc = {"version": "v3"} | ({"v3_max_milestones": cap} if cap else {})
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="minimal", policy="androtmem_official",
                   tool_mode="text", policy_cfg=pc)
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["n_failed"] == 0
    assert scores["metrics"]["ams"] == pytest.approx(7 / 9)  # milestones change the context, not the parsed action
    for ep, texts in _user_texts_by_episode(run_dir, calls).items():
        assert "Milestone Anchors:\nStart" in texts[0]  # official empty-list rendering
        for i, t in enumerate(texts):
            if cap is None:  # every earlier step's anchor, in order
                got = [k for k in range(len(texts)) if f"mock anchor {k} " in t + " "]
                assert got == list(range(i)), (ep, i, got)
            else:  # capped: only the last `cap` anchors (the mock's numbering repeats once capped)
                assert t.count("[context_info] mock anchor") == min(i, cap), (ep, i, t)
    agent = calls[calls.usage_id == "agent"]
    assert (agent.n_images == 1).all()
    assert agent["seg_tokens.memory_injected"].gt(0).all()
    assert agent["seg_tokens.unmatched_text"].sum() == 0, agent["flags"].tolist()
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any()


def test_androtmem_official_version_validation():
    from vagent.memory.protocol_policies import AndroTMemOfficialPolicy
    with pytest.raises(NotImplementedError):
        AndroTMemOfficialPolicy(version="v2")
    with pytest.raises(ValueError):
        AndroTMemOfficialPolicy(version="v3", history_k=3)


def test_androtmem_official_full_history(mock_server, androtmem_data, tmp_path):
    """Official single-turn protocol with ALL actions and ALL earlier screenshots (review §3.2)."""
    ds = {"name": "androtmem", "protocol": "official", **androtmem_data}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="minimal", policy="androtmem_official",
                   tool_mode="text", policy_cfg={"full_history": True})
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert scores["n_failed"] == 0
    agent = calls[calls.usage_id == "agent"].sort_values("t_start")
    for _ep, g in agent.groupby("episode_id"):
        assert list(g.n_images) == list(range(1, len(g) + 1))   # call k sees k earlier screens + the current
    assert agent["seg_tokens.unmatched_text"].sum() == 0, agent["flags"].tolist()
    assert agent.unmatched_image_n.sum() == 0
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()


def test_doc_step_limit_forces_one_final_answer(mock_server, mmlb_data, tmp_path):
    """2026-10-21: at max_steps the doc agent gets one extra call asking for its answer (openhands backend)."""
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="noop", subset={"limit": 1},
                   max_steps=2, name="forced")
    run_dir = run(cfg)
    scores, calls, eps = _load(run_dir)
    assert eps[0]["prediction"] == "forced" and eps[0]["n_llm_calls"] == 3


def test_forced_final_answer_constrains_the_tool(mmlb_data, tmp_path):
    """2026-10-22: a model that ignores the step-limit prompt still answers - the forced call carries a named
    tool_choice for `finish` (and only that call does)."""
    from tests.conftest import free_port
    from tests.mock_vllm import MockServer
    with MockServer(free_port()) as srv:
        ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
              "extractor": {"mode": "none"}}
        cfg = base_cfg(srv.url, ds, tmp_path, backend="openhands", policy="noop", subset={"limit": 1},
                       serve={"served_model_name": "mock-stubborn"}, max_steps=2, name="forced_tool")
        run_dir = run(cfg)
        scores, calls, eps = _load(run_dir)
        assert eps[0]["prediction"] == "forced" and eps[0]["n_llm_calls"] == 3
        reqs = [x["request"] for x in iter_requests(run_dir)]
        choices = [r.get("tool_choice") for r in reqs]
        named = [c for c in choices if isinstance(c, dict)]
        assert named == [{"type": "function", "function": {"name": "finish"}}], choices


@pytest.mark.parametrize("policy,pcfg", [("noop", None),
                                         ("hist_text", {"budget": 4000, "select": "value", "rewrite": "batched",
                                                        "low_water": 0.5, "old": "xml_text", "text_in_budget": True})])
def test_replay_format_errors_skip_the_step(androtmem_data, tmp_path, policy, pcfg):
    """2026-10-21: with `format_error_skip: true` repeated format errors on AndroTMem give the step an ERROR
    action and the task goes on (official protocol) instead of ending the episode. Since 2026-10-25 the
    option is off by default (the episode ends after 3 consecutive format errors; v1 rule, compute bound)."""
    from tests.conftest import free_port
    from tests.mock_vllm import MockServer
    with MockServer(free_port()) as srv:
        ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
        cfg = base_cfg(srv.url, ds, tmp_path, backend="openhands", policy=policy, tool_mode="native",
                       serve={"served_model_name": "mock-textonly"}, name=f"skip_{policy}", max_steps=200,
                       format_error_skip=True, **({"policy_cfg": pcfg} if pcfg else {}))
        run_dir = run(cfg)
        scores, calls, eps = _load(run_dir)
        for ep in eps:
            assert ep["terminated_by"] == "env_done", ep["terminated_by"]
            recs = [r for r in ep["prediction"] if not r.get("image_missing")]
            assert recs and all(r["prediction"]["action"]["action"] == "ERROR" for r in recs)
