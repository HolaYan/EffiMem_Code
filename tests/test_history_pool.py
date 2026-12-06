"""hist_pool (v9): pooled visual features as history levels; markers -> image_embeds at the egress proxy."""
from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("openhands.sdk")

from tests.conftest import base_cfg  # noqa: E402
from tests.test_history_text_e2e import _checks, _with_xml  # noqa: E402
from vagent.core.vision import qwen_image_tokens  # noqa: E402
from vagent.vision.features import pooled_grid  # noqa: E402
from vagent.profiling.recorder import load_request

BASE = {"budget": 700, "select": "value", "rewrite": "batched", "low_water": 0.5, "old": "xml_text",
        "text_in_budget": True, "text_tokenizer": "approx", "pool_levels": [2, 4], "features": "zeros"}


def test_pooled_grid_matches_marker_tokens():
    w, h = 540, 1170                     # the mock screens: merged grid 37 x 17 = 629 tokens
    g2, g4 = pooled_grid(w, h, 2), pooled_grid(w, h, 4)
    assert g2 == (1, 2 * 19, 2 * 9) and g4 == (1, 2 * 10, 2 * 5)
    for g in (g2, g4):
        k = g[1] * g[2] // 4
        assert qwen_image_tokens(g[2] // 2 * 32, g[1] // 2 * 32, 16, 2, 3136, 1003520) == k + 2   # the marker counts k
    assert pooled_grid(64, 64, 4) is None                                                      # 2x2 -> 1 token: no level


def _run(mock_server, data, tmp_path, cfg, name, policy="hist_pool"):
    from vagent.runner import run
    ds = {"name": "androtmem", "protocol": "agent", **data}
    return run(base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy=policy, policy_cfg=cfg,
                        tool_mode="native", probe={"mode": "teacher"}, name=name))


def _flat(run_dir, cid):
    msgs = load_request(run_dir, cid)["request"]["messages"]
    return [p for m in msgs if isinstance(m.get("content"), list) for p in m["content"]]


def test_pooled_levels_e2e(mock_server, androtmem_data, tmp_path):
    data = _with_xml(androtmem_data)
    r = _run(mock_server, data, tmp_path, BASE, "pool")
    calls = _checks(r)
    assert mock_server.state.n_embeds > 0                        # markers reached the server as image_embeds
    assert calls["n_transformed_parts"].fillna(0).sum() == mock_server.state.n_embeds
    # recorded requests keep the markers (counted like the rows that replace them): pooled slot = marker then text
    seen = set()
    for cid in calls.sort_values("t_start").call_id:
        flat = _flat(r, cid)
        print(cid, [(p.get("type"), (p.get("text", "")[:28] if p.get("type") == "text" else p["image_url"]["url"][-22:]))
                    for p in flat])
        for k, p in enumerate(flat):
            if p.get("type") == "image_url" and "/pool" in p["image_url"]["url"]:
                seen.add(p["image_url"]["url"].rsplit("/pool", 1)[1][:1])
                # the note sits next to the marker: after it in the first user turn (obs 0), before it for tool results
                # (OpenHands puts a tool result's text in the tool message and its image in the next user message)
                near = [q.get("text", "") for q in flat[max(0, k - 2):k + 2] if q.get("type") == "text"]
                assert any("on-screen text" in x for x in near), near
        assert not any(p.get("type") == "image_embeds" for p in flat)
    assert "2" in seen                                            # x1/4 level used (x1/16 as the budget allows)
    # the ledger counts the markers: server prompt tokens == ledger total (no unmatched / mismatch flags)
    assert (calls["prompt_tokens"] - calls["ledger_total"]).abs().max() <= 16 if "ledger_total" in calls else True


def test_no_text_screens_keep_pooled_levels_only(mock_server, androtmem_data, tmp_path):
    r = _run(mock_server, androtmem_data, tmp_path, {**BASE, "budget": 1400}, "pool_notext")   # no XML at all
    calls = _checks(r)
    assert mock_server.state.n_embeds > 0
    for cid in calls.call_id:
        flat = _flat(r, cid)
        assert not any(p.get("type") == "text" and "earlier screen (step" in p.get("text", "") for p in flat)  # header hidden
        for k, p in enumerate(flat):
            if p.get("type") == "image_url" and "/pool" in p["image_url"]["url"]:
                nxt = flat[k + 1] if k + 1 < len(flat) else {}
                assert not (nxt.get("type") == "text" and "on-screen text" in nxt.get("text", ""))
    assert any("/pool" in p["image_url"]["url"] for cid in calls.call_id for p in _flat(r, cid) if p.get("type") == "image_url")


def test_rejects_wrong_base_config():
    from vagent.memory.history_pool import HistoryPoolPolicy
    with pytest.raises(ValueError):
        HistoryPoolPolicy(env=None, budget=700, select="value", rewrite="batched", old="xml_text")   # no text_in_budget
    with pytest.raises(ValueError):
        HistoryPoolPolicy(env=None, pool_levels=[4, 2], **{k: v for k, v in BASE.items() if k != "pool_levels"})


@pytest.mark.skipif(not os.environ.get("HF_HOME"), reason="needs the cached Qwen processor (set HF_HOME)")
def test_hf_provider_matches_full_model(tmp_path):
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    from tests.test_pvm_reader import tiny
    from vagent.vision.features import PooledFeatureProvider, load_prefixed
    from vagent.vision.train import vision_features
    m = tiny()
    ck = tmp_path / "tiny_ck"
    m.save_pretrained(ck)
    proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
    proc.save_pretrained(ck)
    sd = load_prefixed(str(ck), "model.visual.")
    assert "blocks.0.attn.qkv.weight" in sd and not any(k.startswith("model.") for k in sd)
    prov = PooledFeatureProvider(str(ck), device="cpu", dtype="float32")
    img = tmp_path / "im.png"
    Image.new("RGB", (160, 96), (30, 120, 200)).save(img)
    feats, g = prov.features(str(img), 1)
    ip = proc.image_processor
    ip.max_pixels, ip.min_pixels = 1003520, 3136
    enc = ip(images=[Image.open(img).convert("RGB")], return_tensors="pt")
    (base, deeps), = vision_features(m, enc["pixel_values"], enc["image_grid_thw"])
    ref = torch.cat([base] + deeps, -1)
    assert feats.shape == ref.shape and torch.allclose(feats, ref, atol=1e-4)
    f2, g2 = prov.features(str(img), 2)
    assert f2.shape[0] == g2[1] * g2[2] // 4 < feats.shape[0] and g2 == pooled_grid(160, 96, 2)
    part, _ = prov.part(str(img), 2)
    assert part["type"] == "image_embeds" and prov.part(str(img), 2)[0] is part   # cached


def test_doc_pages_pooled_in_budget_e2e(mock_server, mmlb_data, tmp_path):
    """2026-10-27 (main-table document arms): hist_pool over pdf_text + keep_cropped; pooled page markers reach the
    server as image_embeds, the ledger agrees with the server, pages keep their text-layer note next to the marker."""
    from vagent.runner import run
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    pcfg = {"budget": 1200, "select": "value", "rewrite": "batched", "low_water": 0.5, "old": "pdf_text",
            "xml_max_chars": 2000, "text_in_budget": True, "keep_cropped": True, "text_tokenizer": "approx",
            "pool_levels": [2, 4], "features": "zeros"}
    r = run(base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_pool", policy_cfg=pcfg,
                     tool_mode="native", name="doc_pool"))
    calls = _checks(r)
    assert mock_server.state.n_embeds > 0
    assert calls["n_transformed_parts"].fillna(0).sum() == mock_server.state.n_embeds
    n_markers = 0
    for cid in calls.sort_values("t_start").call_id:
        flat = _flat(r, cid)
        mk = sum(1 for p in flat if p.get("type") == "image_url" and "/pool" in p["image_url"]["url"])
        # every pooled page keeps its note (text layer, or the header for pages without one) in the same request;
        # OpenHands puts a tool result's texts in the tool message and its images in the next user message
        notes = sum(1 for p in flat if p.get("type") == "text" and ("its text layer" in p["text"] or
                                                                   p["text"].startswith("[earlier image of")))
        assert notes >= mk, (mk, notes)
        n_markers += mk
        assert not any(p.get("type") == "image_embeds" for p in flat)
    assert n_markers > 0


def test_embeds_part_file_mode(tmp_path, monkeypatch):
    """v12: with VAGENT_EMBEDS_DIR the tensor goes to a file (file:// reference), the grid stays inline; the
    provider's LRU removes the file with the evicted entry."""
    import torch

    from vagent.trace.transport import embeds_file, embeds_part, embeds_tensor, embeds_tokens
    from vagent.vision.features import _LRU, drop_embeds_part
    monkeypatch.setenv("VAGENT_EMBEDS_DIR", str(tmp_path / "emb"))
    feats = torch.randn(8, 16).to(torch.bfloat16)
    part = embeds_part(feats, (1, 4, 8))
    f = embeds_file(part)
    assert f is not None and f.exists() and f.parent == tmp_path / "emb" and part["image_embeds"]["image_embeds"] == f"file://{f}"
    assert embeds_tokens(part) == 8 and torch.equal(embeds_tensor(part), feats)
    assert len(part["image_embeds"]["image_embeds"]) < 200
    lru = _LRU(1)
    lru.on_evict = lambda item: drop_embeds_part(item[0])
    lru.put("a", (part, (1, 4, 8)))
    part2 = embeds_part(feats, (1, 4, 8))
    lru.put("b", (part2, (1, 4, 8)))
    assert not f.exists() and embeds_file(part2).exists()
    monkeypatch.delenv("VAGENT_EMBEDS_DIR")
    inline = embeds_part(feats, (1, 4, 8))
    assert embeds_file(inline) is None and torch.equal(embeds_tensor(inline), feats)


def test_lru_overwrite_keeps_old_and_single_flight(tmp_path, monkeypatch):
    """v12 leak fix: a second put of a key keeps the cached value and evicts the newcomer (its file goes); the
    provider encodes an image once even when several threads miss it at the same time."""
    import threading

    import torch
    from PIL import Image

    from vagent.trace.transport import embeds_file, embeds_part
    from vagent.vision import features as F
    from vagent.vision.features import _LRU, drop_embeds_part
    monkeypatch.setenv("VAGENT_EMBEDS_DIR", str(tmp_path / "emb"))
    feats = torch.zeros(8, 16, dtype=torch.bfloat16)
    lru = _LRU(4)
    lru.on_evict = lambda item: drop_embeds_part(item[0])
    a = lru.put("k", (embeds_part(feats, (1, 4, 8)), (1, 4, 8)))
    b_part = embeds_part(feats, (1, 4, 8))
    got = lru.put("k", (b_part, (1, 4, 8)))
    assert got is a and embeds_file(a[0]).exists() and not embeds_file(b_part).exists() and len(lru.d) == 1
    # single flight: a provider whose encoder counts calls
    calls = []

    class P(F.PooledFeatureProvider):
        def __init__(self):
            self.vision, self.scales = dict(F.VISION_DEFAULTS), (2,)
            self.cache, self.cache_full = _LRU(8), _LRU(8)
            self.cache.on_evict = self.cache_full.on_evict = lambda item: drop_embeds_part(item[0])
            self.lock, self._key_locks = threading.Lock(), {}

        def _encode(self, image_path):
            calls.append(image_path)
            import time
            time.sleep(0.05)
            return torch.zeros(1, 4), [torch.zeros(1, 4)] * 3, (1, 2, 2)

        def _pool(self, base, deeps, g, scale):
            k = 1 if scale == 1 else 1
            return torch.zeros(k, 16, dtype=torch.bfloat16), (1, 2, 2)
    img = tmp_path / "i.png"
    Image.new("RGB", (64, 64)).save(img)
    p = P()
    before = set((tmp_path / "emb").glob("*.pt"))
    out = []
    ts = [threading.Thread(target=lambda: out.append(p.part(str(img), 1))) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(calls) == 1 and all(o is out[0] for o in out)
    assert len(set((tmp_path / "emb").glob("*.pt")) - before) == 1   # one file for the one encode (pool2 too small here)
