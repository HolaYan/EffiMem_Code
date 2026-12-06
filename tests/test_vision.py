"""v9 (2026-10-27): pooling, allocator, vision LoRA and the trainer on a TINY random Qwen3-VL (CPU)."""
from __future__ import annotations

import io
import os
import random

import pytest
import torch

pytest.importorskip("transformers")

from tests.test_pvm_reader import tiny  # noqa: E402
from vagent.vision import states as S  # noqa: E402
from vagent.vision.data import HistRecord, build_messages, gold_act, history_items  # noqa: E402
from vagent.vision.lora import attach_vision_lora, lora_state_dict, merge_into_base, trainable_report  # noqa: E402
from vagent.vision.pooling import level_tokens, pool_image, pool_stream, pooled_hw  # noqa: E402


def test_pooling_identity_and_shapes():
    torch.manual_seed(0)
    h2, w2, d = 6, 10, 8
    base = torch.randn(h2 * w2, d)
    deeps = [torch.randn(h2 * w2, d) for _ in range(3)]
    b, ds, g = pool_image(base, deeps, (1, 2 * h2, 2 * w2), "full")
    assert torch.equal(b, base) and all(torch.equal(x, y) for x, y in zip(ds, deeps)) and g == (1, 12, 20)
    b2, ds2, g2 = pool_image(base, deeps, (1, 12, 20), "pool2")
    assert b2.shape == (15, d) and g2 == (1, 6, 10) and all(x.shape == (15, d) for x in ds2)
    b4, _, g4 = pool_image(base, deeps, (1, 12, 20), "pool4")
    assert b4.shape == (6, d) and g4 == (1, 4, 6) and pooled_hw(6, 10, 4) == (2, 3)
    assert not torch.allclose(b4, b2[:6])          # pooling is not prefix truncation
    # the same map on every stream: pooling the stacked streams equals pooling each
    stacked = pool_stream(torch.cat([base] + deeps, -1), h2, w2, 3, 5)
    assert torch.allclose(stacked[:, :d], b2, atol=1e-5)
    assert level_tokens((1, 12, 20), "pool2") == 15 and level_tokens((1, 12, 20), "text") == 0
    # average of a constant grid is the constant
    c = torch.full((h2 * w2, d), 3.0)
    assert torch.allclose(pool_stream(c, h2, w2, 2, 2), torch.full((4, d), 3.0))


def test_allocator_v1():
    items = [{"img_tokens": 1000, "hw": (25, 40), "text_tokens": 300, "placeholder_tokens": 12} for _ in range(6)]
    assert S.allocate_v1(items, 100000) == ["full"] * 6
    lv = S.allocate_v1(items, 4000, 0.5)
    costs = [S.level_cost(l, 1000, (25, 40), 300, 12) for l in lv]
    assert sum(costs) <= 2000 and lv[-1] != "placeholder"
    order = {l: i for i, l in enumerate(S.LEVELS)}
    assert all(order[lv[i]] >= order[lv[i + 1]] for i in range(5))   # older never richer than newer
    lv_u = S.allocate_v1(items, 3000, 0.5, u=3)   # 3 x 1300 > 3000: the batch compresses the first 3 only
    assert lv_u[3:] == ["full"] * 3 and lv_u[:3] != ["full"] * 3
    no_text = [{**it, "text_tokens": 0} for it in items]
    assert "text" not in S.allocate_v1(no_text, 1000)
    st = S.sample_state(items, random.Random(0), p_full=0.0)
    assert st["kind"] == "mixed" and len(st["levels"]) == 6 and st["budget"] in S.BUDGETS
    assert S.sample_state(items, random.Random(0), p_full=1.0)["levels"] == ["full"] * 6
    assert S.level_cost("pool2", 1000, (25, 40), 300, 12) == 13 * 20 + 300


def _png(seed, size=(96, 192)):
    from PIL import Image
    rng = random.Random(seed)
    im = Image.new("RGB", size, (rng.randrange(256), rng.randrange(256), rng.randrange(256)))
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def _gui_record():
    acts = [{"action": "tap", "x": 100 * i, "y": 500} for i in range(5)] + [{"action": "FINISH"}]
    notes = [f"[earlier screen (step {j}), on-screen text:\nscreen {j}]" if j != 2 else None for j in range(6)]
    return HistRecord("T0", "gui", "Open the settings", [_png(i) for i in range(6)], notes, "T0", actions=acts)


def _doc_record():
    notes = [f"[earlier image of page {j + 1} (step {j}), its text layer:\npage {j + 1} text]" for j in range(4)]
    return HistRecord("svqa_1", "doc", "What is on page 2?", [_png(10 + i) for i in range(4)], notes, "deck", answer="a cat")


def test_messages_and_plan():
    rec = _gui_record()
    msgs, plan, _t = build_messages(rec, 4, ["placeholder", "text", "text", "pool2"])
    assert plan == [("pool2", 3), ("full", 4)]
    # harness layout: obs 0 in the first user turn; obs j >= 1 = tool result of action j-1 (+ its text), image in a
    # following user turn with the tool-output note; text-only items have no user turn
    assert msgs[1]["content"][0]["text"] == rec.task and msgs[1]["content"][1]["text"].startswith("[earlier screenshot omitted")
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant", "tool", "user",
                     "assistant", "tool", "user"]
    assert msgs[3]["content"] == "Action recorded for step 0.\n" + rec.texts[1]
    assert msgs[5]["content"] == "Action recorded for step 1.\n[earlier screenshot omitted from history]"  # obs 2: no text
    assert msgs[7]["content"] == "Action recorded for step 2.\n" + rec.texts[3] and msgs[8]["content"][1] == {"type": "image"}
    assert msgs[8]["content"][0]["text"].startswith("[The following images are tool output")
    assert msgs[-2]["content"] == "Action recorded for step 3." and msgs[-1]["content"][1] == {"type": "image"}
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == rec.actions[0]
    full, _, _t = build_messages(rec, 2, ["full", "full"])
    assert [p["type"] for p in full[1]["content"]] == ["text", "image"]              # full image alone, no note
    fullt, _, _t = build_messages(rec, 2, ["full", "full"], full_text=True)
    assert [p["type"] for p in fullt[1]["content"]] == ["text", "image", "text"]
    doc = _doc_record()
    msgs, plan, _t = build_messages(doc, 4, ["text", "pool4", "full", "full"])
    assert plan == [("pool4", 1), ("full", 2), ("full", 3)]
    assert msgs[2]["content"] == [{"type": "text", "text": doc.texts[0]}]
    assert [p["type"] for p in msgs[3]["content"]] == ["text", "image", "text"]
    assert [p["type"] for p in msgs[4]["content"]] == ["text", "image"]
    assert rec.target_text(2).startswith('<tool_call>\n{"name": "act"') and doc.target_text(4) == "a cat"
    assert gold_act({"action": "tap", "bbox": [100, 100, 300, 300], "direction": "up"}, 1000, 2000) == {"action": "tap", "x": 200, "y": 100}
    assert gold_act({"action": "open_app", "value": "Settings", "x": 5, "y": 5, "distance": "medium"}, 1000, 2000) == {"action": "open_app", "value": "Settings"}
    assert gold_act({"action": "swipe", "direction": "up", "distance": "long", "x": 5, "y": 5}, 1000, 2000) == {"action": "swipe", "direction": "up", "distance": "long"}
    items = history_items(doc, 4, lambda s: len(s) // 4, 12)
    assert len(items) == 4 and items[0]["img_tokens"] == items[0]["hw"][0] * items[0]["hw"][1] > 0


def test_lora_attach_merge():
    m = tiny()
    _, params = attach_vision_lora(m, blocks=(1,), r=4, alpha=8, dropout=0.0)
    rep = trainable_report(m)
    assert rep["trainable"] == sum(p.numel() for p in params) > 0
    assert all("visual.blocks.1." in n for n in rep["modules"]) and len(rep["modules"]) == 4
    assert not any(p.requires_grad for n, p in m.named_parameters() if "lora_" not in n)
    x = torch.randn(16, 3 * 2 * 16 * 16)   # one image of grid (1, 4, 4): 16 patches, 4 merged tokens
    grid = torch.tensor([[1, 4, 4]])
    with torch.no_grad():
        for p in params:          # non-zero adapters so the merge is a real test
            p.add_(torch.randn_like(p) * 0.1)
        inner = m.model
        y1 = inner.visual(x.to(inner.visual.dtype), grid_thw=grid, return_dict=True).pooler_output.clone()
        sd = lora_state_dict(m)
        n = merge_into_base(m)
        y2 = inner.visual(x.to(inner.visual.dtype), grid_thw=grid, return_dict=True).pooler_output
    assert n == 4 and len(sd) == 8 and torch.allclose(y1, y2, atol=1e-4)
    assert not any("lora_" in n for n, _ in m.named_parameters())


@pytest.mark.skipif(not os.environ.get("HF_HOME"), reason="needs the cached Qwen processor (set HF_HOME)")
def test_trainer_grads_only_into_lora_and_fits():
    from transformers import AutoProcessor

    from vagent.vision.train import HistTrainer
    proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
    m = tiny()
    _, params = attach_vision_lora(m, blocks=(0, 1), r=4, alpha=8, dropout=0.0)
    tr = HistTrainer(m, proc, params, lr=5e-3, device="cpu", dtype=torch.float32)
    doc = _doc_record()
    l_full, info = tr.eval_loss(doc, 4, ["full"] * 4)
    l_comp, info_c = tr.eval_loss(doc, 4, ["text", "pool4", "pool2", "full"])
    assert torch.isfinite(torch.tensor([l_full, l_comp])).all() and l_full != l_comp
    l_text, info_t = tr.eval_loss(doc, 4, ["text"] * 4)          # no image at all (document answer after text history)
    assert torch.isfinite(torch.tensor(l_text)) and info_t["n_images"] == 0 and info_t["visual_tokens"] == 0
    assert info["n_visual_history"] == 4 and info_c["n_visual_history"] == 3 and info_c["visual_tokens"] < info["visual_tokens"]
    r = tr.step(doc, 4, ["pool2", "pool2", "full", "full"])
    assert r["grad_norm"] > 0 and all(p.grad is not None for p in params)
    assert all(p.grad is None for n, p in m.named_parameters() if "lora_" not in n)
    losses = [tr.step(doc, 4, ["pool2", "pool2", "full", "full"])["loss"] for _ in range(8)]
    assert losses[-1] < losses[0], losses
    # a text-only history still trains through the current image (GUI record)
    gui = _gui_record()
    r2 = tr.step(gui, 3, ["text", "text", "text"])
    assert r2["n_visual_history"] == 0 and r2["grad_norm"] > 0


def test_lora_grad_norm_without_grads_is_zero():
    # A mixed state that keeps no image never touches the vision tower: no LoRA grad, norm 0.0 (svqa_C job 21102756
    # died here with sqrt(int) because sum() over an empty generator returns 0).
    from vagent.vision.lora import lora_grad_norm
    a, b = torch.nn.Parameter(torch.ones(3)), torch.nn.Parameter(torch.ones(2))
    assert lora_grad_norm([a, b]) == 0.0
    a.grad = torch.full((3,), 2.0)
    assert abs(lora_grad_norm([a, b]) - (12 ** 0.5)) < 1e-6


def test_allocate_v1_can_reach_zero_images_when_every_page_has_text():
    # 20 SlideVQA pages (768 visual tokens, OCR text) at budget 4000 with u = n: the oldest-first ladder puts every
    # page on its text rung, so training must tolerate a zero-image state.
    items = [{"img_tokens": 768, "hw": (24, 32), "text_tokens": 150, "placeholder_tokens": 12} for _ in range(20)]
    lv = S.allocate_v1(items, 4000, 0.5, None)
    assert sum(l in S.VISUAL_LEVELS for l in lv) == 0
    assert lv.count("text") == 12 and lv.count("placeholder") == 8      # 12*150 + 8*12 = 1896 <= 0.5 * 4000


# ---- v10 (2026-10-28): per-reader image-token counters for the text ladder on non-Qwen readers -------------------
def test_internvl_image_tokens_matches_vllm_tiling():
    from vagent.core.vision import internvl_image_tokens, image_tokens_for
    # 1080x2400 screenshot (aspect 0.45): closest grid with <= 6 tiles is 1x2 -> 2 tiles + thumbnail = 3 x 256 + 2
    assert internvl_image_tokens(1080, 2400) == 3 * 256 + 2
    # 1654x2339 page (0.707): 2x3 -> 6 tiles + thumbnail = 7 x 256 + 2
    assert internvl_image_tokens(1654, 2339) == 7 * 256 + 2
    # square image: 1x1, no thumbnail
    assert internvl_image_tokens(448, 448) == 256 + 2
    assert image_tokens_for({"counter": "internvl", "max_dynamic_patch": 6}, 1080, 2400) == 3 * 256 + 2


def test_pixtral_image_tokens_matches_mistral_common():
    from vagent.core.vision import pixtral_image_tokens, image_tokens_for
    # 1080x2400 -> longest side 1024: 461x1024 -> 29 cols x 64 rows, one break per row, one end token
    assert pixtral_image_tokens(1080, 2400) == (29 + 1) * 64 + 1
    # 1654x2339 -> 724x1024 -> 46 x 64
    assert pixtral_image_tokens(1654, 2339) == (46 + 1) * 64 + 1
    # small image is not upscaled
    assert pixtral_image_tokens(100, 50) == (7 + 1) * 4 + 1
    assert image_tokens_for({"counter": "pixtral"}, 1080, 2400) == (29 + 1) * 64 + 1


def test_image_tokens_for_default_is_qwen_rule():
    from vagent.core.vision import image_tokens_for, qwen_image_tokens
    v = {"patch_size": 16, "merge_size": 2, "min_pixels": 3136, "max_pixels": 1003520}
    assert image_tokens_for(v, 1080, 2400) == qwen_image_tokens(1080, 2400, 16, 2, 3136, 1003520) == 968
