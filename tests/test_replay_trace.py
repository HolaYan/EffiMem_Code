"""scripts/replay_trace.py replays a recorded run's agent requests in order against a server."""
from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd

from tests.conftest import base_cfg
from vagent.runner import run


def test_replay_trace_against_mock(mock_server, mmlb_data, tmp_path):
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    src = run(base_cfg(mock_server.url, ds, tmp_path, backend="minimal", policy="noop", name="src"))
    out = tmp_path / "replay.json"
    subprocess.run([sys.executable, "scripts/replay_trace.py", "--run", str(src), "--url", mock_server.url,
                    "--concurrency", "2", "--out", str(out)], check=True, capture_output=True)
    res = json.load(open(out))
    s = res["summary"]
    agent = pd.read_parquet(src / "calls.parquet").query("usage_id == 'agent'")
    assert s["calls"] == len(agent) and s["failed_calls"] == 0 and s["episodes"] == agent.episode_id.nunique()
    # per episode the calls are replayed in recorded order, with the recorded prompts
    rec = agent.sort_values("t_start").groupby("episode_id").call_id.apply(list).to_dict()
    got = {}
    for c in res["calls"]:
        got.setdefault(next(ep for ep, ids in rec.items() if c["call_id"] in ids), []).append(c["call_id"])
    assert got == rec
    assert all(c["replay_prompt_tokens"] == c["prompt_tokens"] for c in res["calls"])
    assert s["ideal_computed_tokens"] <= s["prompt_tokens"]
