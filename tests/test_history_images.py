"""hist_images policy on the OpenHands backend (mock vLLM, AndroTMem replay + MMLB)."""
from __future__ import annotations

import json
import re

import pandas as pd
import pytest

from tests.conftest import base_cfg
from vagent.memory.history_images import PLACEHOLDER, PLACEHOLDER_DUP
from vagent.runner import run
from vagent.profiling.recorder import load_request


def _run(mock_server, androtmem_data, tmp_path, name, **policy_cfg):
    ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_images",
                   policy_cfg=policy_cfg, tool_mode="native", name=name)
    run_dir = run(cfg)
    calls = pd.read_parquet(run_dir / "calls.parquet")
    return run_dir, json.load(open(run_dir / "scores.json")), calls[calls.usage_id == "agent"]


def _texts(run_dir, call_id):
    req = load_request(run_dir, call_id)["request"]
    out = []
    for m in req["messages"]:
        c = m.get("content")
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, list):
            out += [p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"]
    return "\n".join(out)


def _clean(agent):
    assert agent.unmatched_image_n.sum() == 0
    assert agent["seg_tokens.unmatched_text"].sum() == 0, agent["flags"].tolist()
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()


def test_keep_last_1_drops_older_images(mock_server, androtmem_data, tmp_path):
    run_dir, scores, agent = _run(mock_server, androtmem_data, tmp_path, "k1", keep_last=1)
    assert scores["n_failed"] == 0 and scores["metrics"]["ams"] == pytest.approx(7 / 9)
    assert agent.n_images.max() == 2  # one history screenshot + the current one
    late = agent.sort_values("t_start").groupby("episode_id").tail(1)
    assert all(PLACEHOLDER in _texts(run_dir, c) for c in late.call_id)
    _clean(agent)
    # evictions are logged as explicit memory ops
    ops = [op for p in (run_dir / "memory").glob("*.jsonl") for l in open(p)
           for op in json.loads(l).get("ops", []) if op["op"] == "evict" and not op.get("implicit")]
    assert ops


def test_text_only_history(mock_server, androtmem_data, tmp_path):
    _, scores, agent = _run(mock_server, androtmem_data, tmp_path, "k0", keep_last=0)
    assert scores["n_failed"] == 0
    assert (agent.n_images == 1).all()
    assert agent["seg_tokens.hist_image"].sum() == 0
    assert agent["seg_tokens.hist_action"].max() > 0  # actions are kept
    _clean(agent)


def test_downscale_keeps_count_and_cuts_tokens(mock_server, androtmem_data, tmp_path):
    _, _, noop = _run(mock_server, androtmem_data, tmp_path, "full")  # keep_last=None: NoOp
    _, scores, agent = _run(mock_server, androtmem_data, tmp_path, "small", keep_last=0, old="downscale", scale=0.5)
    assert scores["n_failed"] == 0
    key = ["episode_id", "step"]
    a = agent.groupby(key).n_images.max().sort_index()
    b = noop.groupby(key).n_images.max().sort_index()
    assert (a.values == b.values).all()  # same number of images, smaller ones
    assert agent["seg_tokens.hist_image"].sum() < 0.5 * noop["seg_tokens.hist_image"].sum()
    _clean(agent)


def test_block_eviction_keeps_prefix_stable_longer(mock_server, androtmem_data, tmp_path):
    from vagent.profiling.run_summary import summarize_run
    d1, _, a1 = _run(mock_server, androtmem_data, tmp_path, "slide", keep_last=1, block=1)
    d3, _, a3 = _run(mock_server, androtmem_data, tmp_path, "block", keep_last=1, block=3)
    r1 = summarize_run(d1, write=False)["cache"]["n_calls"]["rewrite"]
    r3 = summarize_run(d3, write=False)["cache"]["n_calls"]["rewrite"]
    assert r3 < r1
    assert a3.n_images.max() <= 1 + 1 + 3 - 1 + 1  # at most keep_last + block - 1 history + current
    _clean(a3)


def test_dedup_drops_identical_consecutive_screens(mock_server, androtmem_data, tmp_path):
    run_dir, scores, agent = _run(mock_server, androtmem_data, tmp_path, "dedup", dedup=0)
    assert scores["n_failed"] == 0
    assert any(PLACEHOLDER_DUP in _texts(run_dir, c) for c in agent.call_id)
    _clean(agent)


@pytest.mark.parametrize("policy_cfg", [{"keep_last": 0, "old": "downscale"}, {"keep_last": 1},
                                        {"keep_last": 2}, {"keep_last": 0}])
def test_mmlb(mock_server, mmlb_data, tmp_path, policy_cfg):
    # the mock views page 1 twice: expected-content bookkeeping must handle re-emitted files
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_images",
                   policy_cfg=policy_cfg, tool_mode="native")
    run_dir = run(cfg)
    scores = json.load(open(run_dir / "scores.json"))
    assert scores["n_failed"] == 0
    calls = pd.read_parquet(run_dir / "calls.parquet")
    _clean(calls[calls.usage_id == "agent"])


def test_bad_config():
    from vagent.memory.history_images import HistoryImagesPolicy
    with pytest.raises(ValueError):
        HistoryImagesPolicy(old="blur")
    with pytest.raises(ValueError):
        HistoryImagesPolicy(block=0)


def test_full_is_identical_to_noop(mock_server, androtmem_data, tmp_path):
    ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    noop_dir = run(base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="noop",
                            tool_mode="native", name="noop"))
    full_dir, _, _ = _run(mock_server, androtmem_data, tmp_path, "full", keep_last=None)

    def prompts(d):
        calls = pd.read_parquet(d / "calls.parquet").sort_values(["episode_id", "t_start"])
        return [re.sub(r"call_\d+_\d+", "call_ID",
                       json.dumps(load_request(d, c)["request"]["messages"])
                       .replace(str(d), "<RUN>")) for c in calls.call_id]
    a, b = prompts(noop_dir), prompts(full_dir)
    assert len(a) == len(b)
    for x, y in zip(a, b):
        if x != y:
            i = next(k for k in range(min(len(x), len(y))) if x[k] != y[k])
            raise AssertionError(f"first diff: {x[max(0, i - 120):i + 120]!r} vs {y[max(0, i - 120):i + 120]!r}")


@pytest.mark.parametrize("dataset", ["androtmem", "mmlb"])
def test_summary_replaces_history_images_with_vlm_memory(mock_server, androtmem_data, mmlb_data, tmp_path, dataset):
    """old=summary (exp A visual-aware summary): every history image becomes a text memory written by an
    auxiliary VLM call that saw the image; the calls are billed under usage_id=condenser."""
    import json as _json
    import pandas as _pd
    from tests.conftest import base_cfg
    from vagent.memory.history_images import SUMMARY_NOTE
    from vagent.runner import run
    if dataset == "androtmem":
        ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    else:
        ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
              "extractor": {"mode": "none"}}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_images",
                   policy_cfg={"keep_last": 0, "old": "summary"}, tool_mode="native")
    run_dir = run(cfg)
    scores = _json.load(open(run_dir / "scores.json"))
    assert scores["n_failed"] == 0
    calls = _pd.read_parquet(run_dir / "calls.parquet")
    agent, aux = calls[calls.usage_id == "agent"], calls[calls.usage_id == "condenser"]
    assert len(aux) > 0 and (aux.n_images == 1).all()          # one image per summary call
    assert agent["seg_tokens.memory_injected"].sum() > 0          # summaries ride in the agent prompt as memory
    assert agent["seg_tokens.unmatched_text"].sum() == 0, agent["flags"].tolist()
    assert agent.unmatched_image_n.sum() == 0
    assert not agent["flags"].fillna("").str.contains("expected_mismatch").any(), agent["flags"].tolist()
    # the last request of each episode: summaries present, no placeholder (no failed summary)
    last = agent.sort_values("t_start").groupby("episode_id").tail(1)
    prefix = SUMMARY_NOTE.split("{")[0]
    for cid in last.call_id:
        req = _json.dumps(load_request(run_dir, cid)["request"])
        assert prefix in req and "earlier screenshot omitted" not in req


def test_oracle_value_ranks_doc_evidence_pages_first():
    from types import SimpleNamespace
    from vagent.memory.history_images import HistoryImagesPolicy
    p = HistoryImagesPolicy(budget=200, select="oracle_value")
    p.env = SimpleNamespace(info={"evidence_pages": "[2, 7]"}, episode_id="e")
    assert p._evidence_pages() == {2, 7}
    items = [("p2", 100), ("p3", 100), ("p7", 100), ("p9", 100)]          # oldest first
    assert p._select_within_budget(items, 200, {"p2": 0, "p7": 0}) == {"p2", "p7"}
    assert p._select_within_budget(items, 300, {"p2": 0}) == {"p2", "p9", "p7"}   # then newest first
    p.select = "recent"
    assert p._select_within_budget(items, 200) == {"p9", "p7"}


def test_failed_summaries_are_retried_at_most_twice(tmp_path):
    """A dead summarizer must not be called again at every step for every image."""
    from types import SimpleNamespace
    from vagent.core.types import Segment
    from vagent.memory.history_images import MAX_SUMMARY_TRIES, HistoryImagesPolicy
    p = HistoryImagesPolicy(keep_last=0, old="summary")
    p.env = SimpleNamespace(episode_id="e", instruction="t", registry=None)
    p._task_text = lambda: "t"
    p.set_aux_llm("http://127.0.0.1:9", "m")          # nothing listens: every call fails fast
    img = tmp_path / "a.png"
    img.write_bytes(b"x")
    seg = Segment(id="e/s001/i", kind="obs_image", step=1, image_path=str(img))
    for _ in range(10):
        assert p._summary(seg) is None
    assert p.n_summary_calls == MAX_SUMMARY_TRIES
