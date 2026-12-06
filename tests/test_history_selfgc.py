"""hist_selfgc (2026-10-31): plan parsing, masking, and a run on the mock server (images untouched)."""
from __future__ import annotations

import json

import pytest

from vagent.memory.history_selfgc import mask_text, parse_plan


def test_parse_plan_and_mask():
    reply = ('<above_conversation_summary>read pages</above_conversation_summary><gc_plan>'
             '<fold kind="function" reason="stable_artifact">search_text:2</fold>'
             '<mask kind="function" reason="repetitive">function:search_text:1</mask>'
             '<prune kind="function" reason="obsolete"> get_doc_info:1 </prune></gc_plan>')
    assert parse_plan(reply) == [("fold", "search_text:2"), ("mask", "function:search_text:1"), ("prune", "get_doc_info:1")]
    assert parse_plan("<gc_plan></gc_plan>") == [] and parse_plan("no xml") == []
    t = "\n".join(f"line {i}" for i in range(10))
    m = mask_text(t)
    assert m.startswith("line 0\nline 1\n[... masked: 6 lines elided ...]") and m.endswith("line 8\nline 9")
    assert mask_text("short") == "short"


pytest.importorskip("openhands.sdk")


def test_selfgc_e2e_docs(mock_server, mmlb_data, tmp_path):
    from tests.conftest import base_cfg
    from vagent.runner import run
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_selfgc",
                   policy_cfg={"pressure": 0.0, "commit_cut": 0.0}, tool_mode="native")
    run_dir = run(cfg)
    import pandas as pd
    assert json.load(open(run_dir / "scores.json"))["n_failed"] == 0
    calls = pd.read_parquet(run_dir / "calls.parquet")
    agent = calls[calls.usage_id == "agent"]
    assert agent.unmatched_image_n.sum() == 0
    assert (calls.usage_id == "condenser").sum() > 0                  # the planner ran on forked prefixes
    mem = [json.loads(l) for f in (run_dir / "memory").glob("*.jsonl") for l in open(f)]
    st = mem[-1]["state"]["store"]
    assert st["n_plans"] > 0 and {"n_gc_commits", "n_edits", "pending_plans"} <= set(st)
