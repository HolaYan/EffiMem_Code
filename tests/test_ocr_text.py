"""OCR as the screen-text source (vagent/memory/ocr_text.py, hist_text text_source: ocr) and the OCR validation
scripts (experiments/ocr_*.py), with a fake OCR engine (no PaddleOCR / models here).

Checked: reading order / dedupe / score cut / length cap of the OCR text block; the per-task cache round trip and
its stale-cache guard; PaddleOCR 3.x result parsing (dict-like results, numpy boxes, polygons only); through the real
runner + OpenHands + ledger on the mock server: the evicted screen's text in the prompt is the OCR text, not the XML,
same template, ledger clean, and a missing cache fails the episode; XML configs are unchanged by the new option;
the precompute script's wiring and resume; the quality metrics on a known case; the readout's decision rule.
"""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pytest

from vagent.memory.ocr_text import OcrLine, OcrStore, ocr_distill, paddle_lines, reading_order, save_task
from vagent.profiling.recorder import load_request


def L(text, x0, y0, x1, y1, s=0.99):
    return OcrLine(text, (x0, y0, x1, y1), s)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, f"experiments/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reading_order_groups_rows():
    # one visual row whose boxes differ by a few pixels in y, read left to right; then the next row
    lines = [L("\u53d6\u6d88", 400, 102, 480, 140), L("\u6211\u7684\u8ba2\u5355", 20, 100, 200, 138), L("\u5168\u90e8", 20, 200, 90, 238),
             L("\u5f85\u4ed8\u6b3e", 120, 203, 230, 240)]
    assert [l.text for l in reading_order(lines)] == ["\u6211\u7684\u8ba2\u5355", "\u53d6\u6d88", "\u5168\u90e8", "\u5f85\u4ed8\u6b3e"]


def test_ocr_distill_like_xml_distill():
    lines = [L("\u6211\u7684\u8ba2\u5355", 20, 100, 200, 138), L("\u6211\u7684\u8ba2\u5355", 20, 900, 200, 938), L("\u566a\u58f0", 0, 0, 5, 5, s=0.2),
             L("  \u5168\u90e8  \u8ba2\u5355 ", 20, 200, 90, 238)]
    d = ocr_distill(lines, min_score=0.5)
    assert d.text == "\u6211\u7684\u8ba2\u5355\n\u5168\u90e8 \u8ba2\u5355" and d.n_nodes == 2 and not d.truncated
    long = [L(f"line {i} " + "x" * 40, 0, 50 * i, 100, 50 * i + 30) for i in range(40)]
    d2 = ocr_distill(long, max_chars=215)                              # 4 lines + a cut 5th, as xml_text.distill
    assert d2.truncated and d2.n_chars <= 215 and d2.text.endswith("…") and d2.text.count("\n") == 4
    assert ocr_distill([], min_score=0.5).text == ""


def test_cache_round_trip_and_stale_guard(tmp_path):
    save_task(tmp_path, "T/1", {0: {"image_name": "a.png", "size": [540, 1170], "lines": [L("\u8bbe\u7f6e", 1, 2, 3, 4, 0.9)],
                                    "t_s": 0.1}}, {"engine": "fake"})
    st = OcrStore(str(tmp_path))
    got = st.lines("T/1", 0, str(tmp_path / "a.png"))
    assert got == [L("\u8bbe\u7f6e", 1.0, 2.0, 3.0, 4.0, 0.9)] and st.meta == {"engine": "fake"}
    assert st.lines("T/1", 5) is None                                  # no entry: image was missing at OCR time
    with pytest.raises(ValueError):
        st.lines("T/1", 0, str(tmp_path / "other.png"))                 # cache made for another screenshot
    with pytest.raises(FileNotFoundError):
        OcrStore(str(tmp_path)).lines("nope", 0)


def test_paddle_result_parsing():
    d = {"rec_texts": ["\u6211\u7684\u8ba2\u5355", "\u8bbe\u7f6e"], "rec_scores": np.array([0.98, 0.51]),
         "rec_boxes": np.array([[10, 20, 90, 40], [5, 60, 50, 80]]),
         "rec_polys": [np.array([[10, 20], [90, 20], [90, 40], [10, 40]]), np.array([[5, 60], [50, 60], [50, 80], [5, 80]])]}
    assert paddle_lines(d) == [L("\u6211\u7684\u8ba2\u5355", 10, 20, 90, 40, 0.98), L("\u8bbe\u7f6e", 5, 60, 50, 80, 0.51)]
    d2 = {**d, "rec_boxes": np.array([])}                               # no boxes: from the polygons
    assert paddle_lines(d2)[1].box == (5.0, 60.0, 50.0, 80.0)

    class Old:                                                          # older result objects: .json = {"res": ...}
        json = {"res": {"rec_texts": ["a"], "rec_scores": [0.7], "rec_boxes": [[0, 0, 1, 1]]}}
    assert paddle_lines(Old())[0].text == "a"


# ---- the policy, end to end on the mock server --------------------------------------------------------------
pytest.importorskip("openhands.sdk")

from tests.conftest import base_cfg  # noqa: E402
from tests.test_history_text_e2e import _checks, _with_xml  # noqa: E402


def fake_ocr_lines(image_path):
    """Deterministic 'OCR' of the mock screenshots: two lines that are NOT in the mock XML."""
    from pathlib import Path
    stem = Path(image_path).stem
    return [L(f"\u5c4f\u5e55 {stem} \u6587\u5b57", 30, 30, 300, 60), L("\u786e\u8ba4 \u6309\u94ae", 200, 520, 340, 560, 0.95), L("\u6a21\u7cca", 0, 0, 9, 9, 0.1)]


def make_fake_engine():
    return fake_ocr_lines


def _ocr_cache(androtmem_data, tmp_path, monkeypatch):
    mod = load_script("ocr_precompute")
    out = tmp_path / "ocr_cache"
    import yaml
    ds = tmp_path / "ds.yaml"
    ds.write_text(yaml.safe_dump({"name": "androtmem", "protocol": "agent", **androtmem_data}))
    mod.main(["--dataset", str(ds), "--out", str(out), "--engine", "tests.test_ocr_text:make_fake_engine",
              "--limit", "2", "--shuffle"])
    return out, ds, mod


def _run(mock_server, androtmem_data, tmp_path, policy_cfg, name):
    from vagent.runner import run
    ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    return run(base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_text", policy_cfg=policy_cfg,
                        tool_mode="native", probe={"mode": "teacher"}, name=name))


def _last_texts(run_dir, calls):
    out = []
    for cid in calls.sort_values("t_start").groupby("episode_id").tail(1).call_id:
        msgs = load_request(run_dir, cid)["request"]["messages"]
        out += [p["text"] for m in msgs if isinstance(m.get("content"), list) for p in m["content"]
                if p.get("type") == "text" and "on-screen text" in p.get("text", "")]
    return out


def test_precompute_wiring_and_resume(androtmem_data, tmp_path, monkeypatch):
    out, ds, mod = _ocr_cache(_with_xml(androtmem_data), tmp_path, monkeypatch)
    assert sorted(p.name for p in out.glob("T*.json")) == ["T0.json", "T1.json"]
    summ = json.loads((out / "summary.json").read_text())
    assert summ["n_screenshots"] == 9 and summ["lines_mean"] == 3
    before = (out / "T0.json").stat().st_mtime
    mod.main(["--dataset", str(ds), "--out", str(out), "--engine", "tests.test_ocr_text:make_fake_engine",
              "--limit", "2", "--shuffle"])
    assert (out / "T0.json").stat().st_mtime == before                  # same engine -> skipped


def test_ocr_text_in_place_e2e(mock_server, androtmem_data, tmp_path, monkeypatch):
    data = _with_xml(androtmem_data)
    cache, _, _ = _ocr_cache(data, tmp_path, monkeypatch)
    r_xml = _run(mock_server, data, tmp_path, {"keep_last": 1, "old": "xml_text"}, "xml")
    r_ocr = _run(mock_server, data, tmp_path, {"keep_last": 1, "old": "xml_text", "text_source": "ocr",
                                               "ocr": {"dir": str(cache)}}, "ocr")
    c_xml, c_ocr = _checks(r_xml), _checks(r_ocr)                       # ledger clean, no aux model call
    assert c_ocr["seg_tokens.hist_text_obs"].sum() > 0
    assert (c_ocr["seg_tokens.hist_image"] == c_xml["seg_tokens.hist_image"].values).all()   # same images kept
    t_xml, t_ocr = _last_texts(r_xml, c_xml), _last_texts(r_ocr, c_ocr)
    assert t_xml and t_ocr and len(t_xml) == len(t_ocr)
    assert all("total 1599" in t and "app: com.mock.app" in t for t in t_xml)            # the XML text ...
    assert all("\u5c4f\u5e55" in t and "\u786e\u8ba4 \u6309\u94ae" in t and "total 1599" not in t and "app:" not in t and "\u6a21\u7cca" not in t
               for t in t_ocr)                                          # ... replaced by the OCR text (score cut applied)
    assert all(t.startswith("[earlier screen (step ") for t in t_ocr)   # same template
    # shorthand old: ocr_text == old: xml_text + text_source: ocr
    r2 = _run(mock_server, data, tmp_path, {"keep_last": 1, "old": "ocr_text", "ocr": {"dir": str(cache)}}, "ocr2")
    assert _last_texts(r2, _checks(r2)) == t_ocr


def test_missing_ocr_cache_fails_loudly(mock_server, androtmem_data, tmp_path):
    run_dir = _run(mock_server, _with_xml(androtmem_data), tmp_path,
                   {"keep_last": 1, "old": "ocr_text", "ocr": {"dir": str(tmp_path / "empty")}}, "noocr")
    eps = [json.load(open(p)) for p in (run_dir / "episodes").glob("*.json")]
    assert eps and all(e["terminated_by"] == "error" and "OCR cache" in (e.get("error") or "") for e in eps)


def test_config_validation_and_xml_unchanged():
    from vagent.memory.history_text import HistoryTextPolicy
    with pytest.raises(ValueError):
        HistoryTextPolicy(env=None, old="drop", text_source="ocr", ocr={"dir": "x"})       # needs the text path
    with pytest.raises(ValueError):
        HistoryTextPolicy(env=None, old="ocr_text")                                          # needs ocr.dir
    with pytest.raises(ValueError):
        HistoryTextPolicy(env=None, old="ocr_text", ocr={"dir": "x"}, budget=4000, select="value", w_text=0.5)
    with pytest.raises(ValueError):
        HistoryTextPolicy(env=None, old="xml_text", ocr={"dir": "x"})                         # ocr cfg without ocr
    p = HistoryTextPolicy(env=None, old="xml_text")
    assert p.text_source == "xml" and p.ocr_store is None and ",xml_text," in p.implicit_evict_reason
    q = HistoryTextPolicy(env=None, old="ocr_text", ocr={"dir": "x"})
    assert q.xml and q.text_source == "ocr" and ",ocr_text," in q.implicit_evict_reason


# ---- the validation scripts ---------------------------------------------------------------------------------
def _half_right(image_path):
    """Finds the mock XML text ("Order T<t>-<k> total 1599") on even steps only, plus one line the XML lacks."""
    from pathlib import Path
    stem = Path(image_path).stem                 # t<t>_s<k>
    t, k = stem[1], int(stem.split("_s")[1])
    out = [L("\u53f3\u4e0a\u89d2 \u83dc\u5355", 400, 10, 520, 40)]
    if k % 2 == 0:
        out.append(L(f"Order T{t}-{k} total 1599", 20, 100, 520, 160))
    return out


def half_right_engine():
    return _half_right


def test_quality_metrics(androtmem_data, tmp_path):
    import yaml
    data = _with_xml(androtmem_data)
    ds = tmp_path / "ds.yaml"
    ds.write_text(yaml.safe_dump({"name": "androtmem", "protocol": "agent", **data}))
    load_script("ocr_precompute").main(["--dataset", str(ds), "--out", str(tmp_path / "eng"), "--engine",
                                        "tests.test_ocr_text:half_right_engine", "--limit", "2", "--shuffle"])
    out = tmp_path / "q"
    load_script("ocr_quality").main(["--dataset", str(ds), "--ocr", str(tmp_path / "eng"), "--limit", "2", "--shuffle",
                                     "--out", str(out)])
    res = json.loads((out / "quality.json").read_text())["engines"]["eng"]["summary"]
    rows = [json.loads(x) for x in open(out / "screens_eng.jsonl")]
    assert len(rows) == 9 and all(r["n_text"] == 1 for r in rows)
    exp = sum(r["gold_pos"] % 2 == 0 for r in rows) / len(rows)          # one XML text item per screen
    assert abs(res["all"]["text_item_recall"] - exp) < 1e-9
    assert res["all"]["ocr_empty_where_xml_text"] == 0
    found = sum(r["gold_pos"] % 2 == 0 for r in rows)
    assert abs(res["all"]["ocr_line_precision_proxy"] - found / (len(rows) + found)) < 1e-9   # the menu line never matches
    assert (out / "README.md").exists() and (out / "examples_eng.md").read_text().count("\n## ") == 9
