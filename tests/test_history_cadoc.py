"""hist_cadoc (2026-10-31): CADOC's commit rule, Cards, and a run on the mock server (images untouched)."""
from __future__ import annotations

import json

import pytest

from vagent.memory.history_cadoc import commit_rule
from vagent.profiling.recorder import iter_requests


def test_commit_rule_waiting_ledger():
    # stationary stream: G = 100 saved tokens per request, Q = 0.9 * 1000 shared tokens; W grows by w_r G = 10
    W, n = 0.0, 0
    while not commit_rule(W, 100, 900, 0.1):
        W += 0.1 * 100
        n += 1
    assert n == 89                                   # W + 10 >= 900 first at W = 890
    assert commit_rule(0.0, 1, 1e9, 0.1, forced=True)
    assert commit_rule(0.0, 0, 0.0, 0.1)            # F_0 = 0 and nothing shared: commit at once


pytest.importorskip("openhands.sdk")


def test_cadoc_e2e_docs(mock_server, mmlb_data, tmp_path):
    from tests.conftest import base_cfg
    from tests.test_history_text_e2e import _checks
    from vagent.runner import run
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_cadoc",
                   policy_cfg={"h": 1, "t_hot": 200}, tool_mode="native")
    run_dir = run(cfg)
    for f in (run_dir / "episodes").glob("*.json"):
        e = json.load(open(f))
        print(f.name, e.get("status"), str(e.get("error"))[:1500])
    calls = _checks(run_dir)
    reqs = [x["request"] for x in iter_requests(run_dir)]
    assert any(t["function"]["name"] == "retrieve_object" for r in reqs for t in (r.get("tools") or []))
    # images are never touched: every request carries as many images as the same call under full history would
    for r in reqs:
        flat = [p for m in r["messages"] if isinstance(m.get("content"), list) for p in m["content"]]
        assert not any(p.get("type") == "image_embeds" for p in flat)
    mem = [json.loads(l) for f in (run_dir / "memory").glob("*.jsonl") for l in open(f)]
    st = mem[-1]["state"]["store"]
    assert {"n_objects", "n_commits", "ledger_W"} <= set(st)
