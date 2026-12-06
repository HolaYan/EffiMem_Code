"""hist_text through the real runner + OpenHands backend + ledger, on the mock server (needs the OpenHands
SDK; skipped otherwise). Checks the plumbing the unit tests cannot: the XML text and the oracle-state block
reach the prompt, the ledger credits them (hist_text_obs / memory_injected) with no unmatched text and no
expected-content mismatch, and no auxiliary model call is made.
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("openhands.sdk")

from tests.conftest import base_cfg  # noqa: E402
from vagent.profiling.recorder import load_request, iter_requests


def _with_xml(androtmem_data):
    """Add a small uiautomator XML to every gold step of the mock GT (inline, as in merged_anno_new.jsonl)."""
    gt = androtmem_data["gt_file"]
    tasks = [json.loads(x) for x in open(gt).read().splitlines() if x.strip()]
    for t in tasks:
        for k, st in enumerate(t["steps"]):
            st["image_xml"] = (
                "<?xml version='1.0' encoding='UTF-8' standalone='yes' ?><hierarchy rotation=\"0\">"
                '<node index="0" text="" class="android.widget.FrameLayout" package="com.mock.app" content-desc="" '
                'bounds="[0,0][540,1170]">'
                f'<node index="0" text="Order {t["task_id"]}-{k} total 1599" class="android.widget.TextView" '
                'package="com.mock.app" content-desc="" bounds="[20,100][520,160]" />'
                "</node></hierarchy>")
    with open(gt, "w") as f:
        f.write("\n".join(json.dumps(x) for x in tasks))
    return androtmem_data


def _run(mock_server, androtmem_data, tmp_path, policy_cfg, **run_kw):
    from vagent.runner import run
    ds = {"name": "androtmem", "protocol": "agent", **_with_xml(androtmem_data)}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_text",
                   policy_cfg=policy_cfg, tool_mode="native")
    cfg.update(run_kw)
    return run(cfg)


def _checks(run_dir):
    import pandas as pd
    assert json.load(open(run_dir / "scores.json"))["n_failed"] == 0
    calls = pd.read_parquet(run_dir / "calls.parquet")
    assert set(calls.usage_id) == {"agent"}                                  # no model call for the text
    assert calls["seg_tokens.unmatched_text"].sum() == 0, calls["flags"].tolist()
    assert calls.unmatched_image_n.sum() == 0
    assert not calls["flags"].fillna("").str.contains("expected_mismatch").any(), calls["flags"].tolist()
    return calls


def test_all_history_as_xml_text_e2e(mock_server, androtmem_data, tmp_path):
    run_dir = _run(mock_server, androtmem_data, tmp_path, {"keep_last": 0, "old": "xml_text"})
    calls = _checks(run_dir)
    assert calls["seg_tokens.hist_text_obs"].sum() > 0 and calls["seg_tokens.hist_image"].sum() == 0
    last = calls.sort_values("t_start").groupby("episode_id").tail(1)
    for cid in last.call_id:
        req = json.dumps(load_request(run_dir, cid)["request"])
        assert "on-screen text" in req and "total 1599" in req and "earlier screenshot omitted" not in req


def test_oracle_state_e2e(mock_server, androtmem_data, tmp_path):
    # mock GT: the last step of each task links to step 0 with relation context_use
    run_dir = _run(mock_server, androtmem_data, tmp_path,
                   {"budget": 4000, "select": "value", "rewrite": "batched", "oracle_state": True})
    calls = _checks(run_dir)
    assert calls["seg_tokens.memory_injected"].sum() > 0


def test_teacher_probe_xml_text(mock_server, androtmem_data, tmp_path):
    from vagent.runner import run
    ds = {"name": "androtmem", "protocol": "agent", **_with_xml(androtmem_data)}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_text",
                   policy_cfg={"budget": 1000, "select": "value", "rewrite": "batched", "old": "xml_text",
                               "w_text": 0.5}, tool_mode="native", probe={"mode": "teacher"})
    _checks(run(cfg))


def test_doc_pages_as_pdf_text_e2e(mock_server, mmlb_data, tmp_path):
    # documents (2026-10-19): an evicted page image comes back as its PDF text layer, in place, no model call
    from vagent.runner import run
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_text",
                   policy_cfg={"keep_last": 0, "old": "pdf_text"}, tool_mode="native")
    run_dir = run(cfg)
    calls = _checks(run_dir)
    assert calls["seg_tokens.hist_text_obs"].sum() > 0  # (the newest view stays an image after a text-only step)
    reqs = [json.dumps(x["request"]) for x in iter_requests(run_dir)]
    assert any("its text layer" in r and "The revenue growth in year" in r for r in reqs)
    assert not any("earlier screenshot omitted" in r for r in reqs)


def test_doc_pages_text_thumb_in_budget_e2e(mock_server, mmlb_data, tmp_path):
    # P1 (2026-10-20): documents with text + 64-token thumbnail, everything charged to one budget; the ledger and
    # the policy's expectation must agree on every call (no unmatched content, no expected mismatch)
    from vagent.runner import run
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_text_thumb",
                   policy_cfg={"budget": 2000, "select": "value", "rewrite": "batched", "low_water": 0.5,
                               "old": "pdf_text", "thumb_tokens": 64, "text_in_budget": True,
                               "text_tokenizer": "approx"}, tool_mode="native")
    run_dir = run(cfg)
    calls = _checks(run_dir)
    assert calls["seg_tokens.hist_text_obs"].sum() > 0
    reqs = [json.dumps(x["request"]) for x in iter_requests(run_dir)]
    assert any("its text layer" in r for r in reqs)


@pytest.mark.parametrize("policy", ["hist_text", "hist_text_thumb"])
def test_doc_v2_options_e2e(mock_server, mmlb_data, tmp_path, policy):
    # harness v2 (2026-10-21): progress note, short texts, protected recent pages, thin-text ordering through the
    # runner and ledger; small budget so that everything is exercised
    from vagent.runner import run
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    pcfg = {"budget": 600, "select": "value", "rewrite": "batched", "low_water": 0.5, "old": "pdf_text",
            "text_in_budget": True, "text_tokenizer": "approx", "protect_recent": 1, "thin_text": 0.2,
            "min_text_chars": 60, "progress_note": True}
    if policy == "hist_text_thumb":
        pcfg["thumb_tokens"] = 64
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy=policy, policy_cfg=pcfg,
                   tool_mode="native", name=f"v2_{policy}")
    run_dir = run(cfg)
    calls = _checks(run_dir)
    reqs = [json.dumps(x["request"]) for x in iter_requests(run_dir)]
    assert any("[pages viewed so far" in r for r in reqs)


def test_gui_short_text_e2e(mock_server, androtmem_data, tmp_path):
    run_dir = _run(mock_server, androtmem_data, tmp_path,
                   {"budget": 1, "select": "value", "rewrite": "batched", "low_water": 0.5, "old": "xml_text",
                    "text_in_budget": True, "text_tokenizer": "approx", "min_text_chars": 20})
    _checks(run_dir)


def _requests(run_dir):
    out = []
    for d in iter_requests(run_dir):
        out.append(d["request"])
    return out


def _n_images(req):
    return sum(1 for m in req["messages"] if isinstance(m.get("content"), list)
               for c in m["content"] if isinstance(c, dict) and c.get("type") == "image_url")


def test_doc_final_restore_e2e(mock_server, mmlb_data, tmp_path):
    # method v3 (2026-10-23): at the forced final answer the most-viewed pages come back as images
    from vagent.runner import run
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    pcfg = {"budget": 600, "select": "value", "rewrite": "batched", "low_water": 0.5, "old": "pdf_text",
            "text_in_budget": True, "text_tokenizer": "approx", "final_restore": 2}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_text", policy_cfg=pcfg,
                   tool_mode="native", name="v3_final_restore", max_steps=4)
    run_dir = run(cfg)
    _checks(run_dir)
    reqs = _requests(run_dir)
    final = [r for r in reqs if "reached the step limit" in json.dumps(r["messages"][-1])]
    assert final
    for f in final:   # the forced call carries more images than the call before it (same history otherwise)
        prev = max((r for r in reqs if len(r["messages"]) < len(f["messages"])
                    and r["messages"][1] == f["messages"][1]), key=lambda r: len(r["messages"]))
        assert _n_images(f) > _n_images(prev)


def test_gui_action_log_e2e(mock_server, androtmem_data, tmp_path):
    # method v3 (2026-10-23): the agent's earlier actions, tap targets named from the XML
    run_dir = _run(mock_server, androtmem_data, tmp_path,
                   {"budget": 1, "select": "value", "rewrite": "batched", "low_water": 0.5, "old": "xml_text",
                    "text_in_budget": True, "text_tokenizer": "approx", "action_log": 30})
    _checks(run_dir)
    reqs = [json.dumps(r, ensure_ascii=False) for r in _requests(run_dir)]
    assert any("[your actions so far" in r for r in reqs)


def test_gui_progress_record_e2e(mock_server, androtmem_data, tmp_path):
    # 2026-10-24: run option progress_record; the record stays in the agent's tool-call history, actions unchanged
    run_dir = _run(mock_server, androtmem_data, tmp_path,
                   {"budget": 1, "select": "value", "rewrite": "batched", "low_water": 0.5, "old": "xml_text",
                    "text_in_budget": True, "text_tokenizer": "approx"}, progress_record=True)
    _checks(run_dir)
    reqs = _requests(run_dir)
    assert "task record" in json.dumps(reqs[0])                         # system prompt line
    assert any("mock record 1" in json.dumps(r) for r in reqs)          # earlier records stay in the history
    eps = [json.load(open(f)) for f in (run_dir / "episodes").glob("*.json")]
    assert all(e["n_invalid_args"] == 0 and e["extra"]["progress_record"] for e in eps)
    assert all("progress" not in str(p) for e in eps for p in e["prediction"])
