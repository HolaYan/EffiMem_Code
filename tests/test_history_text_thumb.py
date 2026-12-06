"""hist_text_thumb (PVM proxy, G0): an evicted screen keeps its verbatim text AND a ~64-token thumbnail, in place."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("openhands.sdk")

from tests.conftest import base_cfg  # noqa: E402
from tests.test_history_text_e2e import _checks, _with_xml  # noqa: E402
from vagent.memory.history_text_thumb import thumb_size  # noqa: E402
from vagent.profiling.recorder import load_request


def test_thumb_size():
    w, h = thumb_size(1080, 2374, 64)
    assert abs(w / h - 1080 / 2374) < 0.01 and 55 <= (w / 32) * (h / 32) <= 70


def _run(mock_server, androtmem_data, tmp_path, cfg, name):
    from vagent.runner import run
    ds = {"name": "androtmem", "protocol": "agent", **_with_xml(androtmem_data)}
    return run(base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_text_thumb",
                        policy_cfg=cfg, tool_mode="native", probe={"mode": "teacher"}, name=name))


def test_text_plus_thumbnail_in_place(mock_server, androtmem_data, tmp_path):
    base = {"keep_last": 1, "old": "xml_text"}
    r0 = _run(mock_server, androtmem_data, tmp_path, {**base, "thumb_tokens": 0}, "t0")
    r1 = _run(mock_server, androtmem_data, tmp_path, {**base, "thumb_tokens": 64}, "t64")
    c0, c1 = _checks(r0), _checks(r1)
    assert c1.n_images.sum() > c0.n_images.sum()            # thumbnails added
    assert c1["seg_tokens.hist_text_obs"].sum() == c0["seg_tokens.hist_text_obs"].sum()   # same text
    last = c1.sort_values("t_start").groupby("episode_id").tail(1)
    for cid in last.call_id:
        msgs = load_request(r1, cid)["request"]["messages"]
        flat = [p for m in msgs if isinstance(m.get("content"), list) for p in m["content"]]
        print([(p.get("type"), (p.get("text", "")[:30] if p.get("type") == "text" else p["image_url"]["url"][-24:]))
               for p in flat])
        texts = [k for k, p in enumerate(flat) if p.get("type") == "text" and "on-screen text" in p.get("text", "")]
        thumbs = [k for k, p in enumerate(flat) if p.get("type") == "image_url" and "thumb64" in p["image_url"]["url"]]
        # one thumbnail per screen text, each after its text and before the next screen text (OpenHands may put
        # a tool result's image into the following user message, so "right after" is not guaranteed)
        assert len(thumbs) == len(texts) > 0
        for a, b, nxt in zip(texts, thumbs, texts[1:] + [len(flat)]):
            assert a < b < nxt, (a, b, nxt)


def _flat(run_dir, cid):
    msgs = load_request(run_dir, cid)["request"]["messages"]
    return [p for m in msgs if isinstance(m.get("content"), list) for p in m["content"]]


def test_region_crop_in_place(mock_server, androtmem_data, tmp_path):
    base = {"keep_last": 1, "old": "xml_text", "thumb_tokens": 0}
    r0 = _run(mock_server, androtmem_data, tmp_path, base, "r0")
    r1 = _run(mock_server, androtmem_data, tmp_path, {**base, "crop_region": True}, "rc")
    c0, c1 = _checks(r0), _checks(r1)
    assert c1.n_images.sum() > c0.n_images.sum()            # region crops added
    assert c1["seg_tokens.hist_text_obs"].sum() == c0["seg_tokens.hist_text_obs"].sum()
    last = c1.sort_values("t_start").groupby("episode_id").tail(1)
    for cid in last.call_id:
        flat = _flat(r1, cid)
        texts = [k for k, p in enumerate(flat) if p.get("type") == "text" and "on-screen text" in p.get("text", "")]
        crops = [k for k, p in enumerate(flat) if p.get("type") == "image_url" and "/region_" in p["image_url"]["url"]]
        assert len(crops) == len(texts) > 0                 # every mock step but FINISH has a tap bbox
        for a, b, nxt in zip(texts, crops, texts[1:] + [len(flat)]):
            assert a < b < nxt, (a, b, nxt)


def test_kept_scale_same_images_fewer_tokens(mock_server, androtmem_data, tmp_path):
    base = {"keep_last": 2, "old": "xml_text", "thumb_tokens": 0}
    r0 = _run(mock_server, androtmem_data, tmp_path, base, "k0")
    r1 = _run(mock_server, androtmem_data, tmp_path, {**base, "kept_scale": 0.5}, "k5")
    c0, c1 = _checks(r0), _checks(r1)
    assert c1.n_images.sum() == c0.n_images.sum()            # the same images are kept
    assert 0 < c1["seg_tokens.hist_image"].sum() < 0.5 * c0["seg_tokens.hist_image"].sum()
    last = c1.sort_values("t_start").groupby("episode_id").tail(1)
    for cid in last.call_id:
        urls = [p["image_url"]["url"] for p in _flat(r1, cid) if p.get("type") == "image_url"]
        assert all("/kept_" in u for u in urls[:-1]) and "/kept_" not in urls[-1]   # current screen untouched
