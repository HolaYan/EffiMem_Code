"""Reader families (vagent/vision/families.py, v12): tile / crop layouts, exact per-level token counts, the pooling
operator, prompt expansion with pooled placeholder counts and the text-mode (OpenHands in-context function calling)
message conversion. CPU only; tokenizers / processors come from the HF cache, no weights are loaded."""
from __future__ import annotations

import pytest
import torch
from PIL import Image

from vagent.vision import data as D
from vagent.vision import states as S
from vagent.vision.families import Idefics3Family, InternVLFamily, KimiVLFamily, family_of, pool_grid, pooled_count

INTERNVL = "OpenGVLab/InternVL3_5-8B"
IDEFICS = "HuggingFaceM4/Idefics3-8B-Llama3"
KIMI = "moonshotai/Kimi-VL-A3B-Instruct"


def _gui_record(tmp_path, n=3, size=(1080, 2400)) -> D.HistRecord:
    paths = []
    for k in range(n):
        p = tmp_path / f"s{k}.png"
        Image.new("RGB", size, (20 * k, 40, 60)).save(p)
        paths.append(str(p))
    notes = [D.XML_NOTE.format(step=k, text=f"screen {k}: Settings > Wi-Fi") for k in range(n)]
    acts = [{"action": "tap", "x": 100 + k, "y": 200} for k in range(n)]
    return D.HistRecord("r", "gui", "turn on Wi-Fi", paths, notes, cluster="r", actions=acts)


def test_family_of():
    assert family_of("OpenGVLab/InternVL3_5-8B") == "internvl"
    assert family_of("HuggingFaceM4/Idefics3-8B-Llama3") == "idefics3"
    assert family_of("Qwen/Qwen3-VL-8B-Instruct") == "qwen3vl"
    assert family_of(KIMI) == "kimivl" and family_of("runs/vision/kimivl_atm_C_merged") == "qwen3vl"


def test_internvl_tiles_and_level_tokens():
    f = InternVLFamily(INTERNVL, max_dynamic_patch=6)
    assert f.grid(1080, 2400) == (1, 2) and f.n_tiles(1080, 2400) == 3
    assert f.level_tokens(1080, 2400) == {"full": 768, "pool2": 192, "pool4": 48}
    assert f.level_tokens(448, 448) == {"full": 256, "pool2": 64, "pool4": 16}
    enc = f.pixels([Image.new("RGB", (1080, 2400), (10, 20, 30)), Image.new("RGB", (448, 448), (0, 0, 0))])
    assert tuple(enc.tensors["pixel_values"].shape) == (4, 3, 448, 448)
    assert enc.n_sub == [3, 1] and enc.layout == [(1, 2), (1, 1)]
    # ImageNet normalisation of a mid-grey pixel
    x = enc.tensors["pixel_values"][3, :, 0, 0]
    assert torch.allclose(x, (torch.tensor([0.0, 0.0, 0.0]) - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225]), atol=1e-4)


def test_pool_grid_averages_every_tile_separately():
    d = 5
    feats = torch.arange(3, dtype=torch.float32).repeat_interleave(256).unsqueeze(1).expand(-1, d).clone()  # tile i == i
    p2 = pool_grid(feats, 3, 16, 2)
    assert p2.shape == (3 * 64, d) and torch.allclose(p2[64:128], torch.ones(64, d)) and torch.allclose(p2[128:], 2 * torch.ones(64, d))
    p4 = pool_grid(feats, 3, 16, 4)
    assert p4.shape == (3 * 16, d) and torch.allclose(p4[:16], torch.zeros(16, d))
    assert pool_grid(feats, 3, 16, 1) is feats
    assert pooled_count(13, 2) == 49 and pooled_count(13, 4) == 16 and pooled_count(16, 4) == 16
    # a 13 x 13 grid: non-uniform bins, still the mean of a constant tile
    g = torch.full((2 * 169, 3), 7.0)
    assert torch.allclose(pool_grid(g, 2, 13, 2), torch.full((2 * 49, 3), 7.0))


def test_text_mode_messages_are_openhands_in_context_function_calling(tmp_path):
    rec = _gui_record(tmp_path)
    msgs, plan, tgt = D.build_messages(rec, 2, ["pool2", "full"], tool_mode="text")
    assert plan == [("pool2", 0), ("full", 1), ("full", 2)]
    assert tgt["role"] == "assistant" and isinstance(tgt["content"], str)
    assert tgt["content"].startswith("<function=act>") and "<parameter=action>tap</parameter>" in tgt["content"]
    assert msgs[0]["role"] == "system" and "<function=" in msgs[0]["content"] and "act" in msgs[0]["content"]
    assert not any(m.get("tool_calls") for m in msgs) and all(m["role"] != "tool" for m in msgs)
    # the earlier action is in the prompt as text, its result as a user turn; image placeholders survive
    joined = " ".join(str(m.get("content")) for m in msgs)
    assert "<function=act>" in joined and "Action recorded for step 0." in joined
    assert sum(str(m.get("content")).count("'type': 'image'") for m in msgs) == 3
    # native mode is unchanged
    n_msgs, n_plan, n_tgt = D.build_messages(rec, 2, ["pool2", "full"])
    assert n_tgt["tool_calls"][0]["function"]["arguments"] == rec.actions[2] and n_plan == plan


def test_internvl_prompt_expands_pooled_counts(tmp_path):
    f = InternVLFamily(INTERNVL)
    tok = f.tokenizer()
    rec = _gui_record(tmp_path)
    msgs, plan, tgt = D.build_messages(rec, 2, ["pool2", "full"], tool_mode="text")
    enc = f.pixels([rec.image_bytes(j) for _l, j in plan])
    counts = [192, 768, 768]
    prompt = f.prompt(msgs, enc, counts, generation=True)
    full = f.prompt(msgs + [tgt], enc, counts, generation=False)
    assert full.startswith(prompt) and full[len(prompt):].startswith("<function=act>")
    ids = tok(prompt, add_special_tokens=False).input_ids
    assert ids.count(f.image_token_id) == sum(counts)
    assert prompt.count("<img>") == 3 and prompt.count("</img>") == 3 and "<image>" not in prompt
    assert prompt.rstrip().endswith("<|im_start|>assistant")
    items = D.history_items(rec, 2, f.count_text if hasattr(f, "count_text") else (lambda s: len(tok(s, add_special_tokens=False).input_ids)), 12, family=f)
    assert [it["img_tokens"] for it in items] == [768, 768] and items[0]["level_tokens"]["pool4"] == 48


def test_idefics3_layout_levels_prompt(tmp_path):
    f = Idefics3Family(IDEFICS, longest_edge=1092)
    assert f.layout(1080, 2400) == (3, 2) and f.n_sub(1080, 2400) == 7
    assert f.level_tokens(1080, 2400) == {"full": 7 * 169, "pool2": 7 * 49, "pool4": 7 * 16}
    rec = _gui_record(tmp_path)
    msgs, plan, tgt = D.build_messages(rec, 1, ["pool4"], tool_mode="text")
    enc = f.pixels([rec.image_bytes(j) for _l, j in plan])
    assert enc.n_sub == [7, 7] and tuple(enc.tensors["pixel_values"].shape)[:2] == (1, 14) and enc.layout == [(3, 2), (3, 2)]
    counts = [7 * 16, 7 * 169]
    prompt = f.prompt(msgs, enc, counts, generation=True)
    assert prompt.count("<image>") == sum(counts) and "<row_3_col_2>" in prompt and prompt.count("<global-img>") == 2
    assert prompt.count("<fake_token_around_image>") == 2 * (6 + 2)
    full = f.prompt(msgs + [tgt], enc, counts, generation=False)
    assert full.startswith(prompt) and "<function=act>" in full[len(prompt):] and full[len(prompt):].rstrip().endswith("<end_of_utterance>")
    ids = f.tokenizer()(prompt, add_special_tokens=False).input_ids
    assert ids.count(f.image_token_id) == sum(counts)
    assert f.image_string(2, 0, 0) == "<fake_token_around_image><global-img><image><image><fake_token_around_image>"


def test_level_tokens_drive_the_allocator():
    lt = {"full": 1183, "pool2": 343, "pool4": 112}
    items = [{"img_tokens": 1183, "hw": None, "level_tokens": lt, "text_tokens": 100, "placeholder_tokens": 12} for _ in range(4)]
    assert S.level_cost("pool2", 1183, None, 100, 12, lt) == 443 and S.level_cost("text", 1183, None, 100, 12, lt) == 100
    lv = S.allocate_v1(items, budget=2000, low_water=0.5)
    cost = sum(S.level_cost(l, 1183, None, 100, 12, lt) for l in lv)
    assert cost <= 1000 and lv != ["full"] * 4 and lv[-1] in ("full", "pool2", "pool4")


def test_kimivl_grid_levels_pool_prompt(tmp_path):
    from vagent.core.vision import hf_image_tokens
    f = KimiVLFamily(KIMI)
    r, c = f.grid(1080, 2400)
    assert (r, c) == (48, 22) and r * c + 4 == hf_image_tokens(KIMI, 1080, 2400)   # served count = pads + 4 wrapper tokens
    lt = f.level_tokens(1080, 2400)
    assert lt["full"] == 1056 and lt["pool2"] == -(-r // 2) * -(-c // 2) and lt["pool4"] == -(-r // 4) * -(-c // 4)
    rec = _gui_record(tmp_path)
    msgs, plan, tgt = D.build_messages(rec, 2, ["pool4", "full"], tool_mode="text")
    enc = f.pixels([rec.image_bytes(j) for _l, j in plan])
    assert enc.layout == [(r, c)] * 3 and enc.n_sub == [1, 1, 1]
    assert enc.tensors["pixel_values"].shape[0] == 3 * 4 * r * c        # 14 px patches before the 2 x 2 merge
    # pooling: a feature map that is constant per row keeps its row profile at a coarser height
    feats = torch.arange(r, dtype=torch.float32).repeat_interleave(c).unsqueeze(1).expand(-1, 4).clone()
    p4 = f.pool(feats, 1, "pool4", layout=(r, c))
    assert p4.shape == (lt["pool4"], 4) and f.pool(feats, 1, "full", layout=(r, c)) is feats
    assert torch.allclose(p4.view(-(-r // 4), -(-c // 4), 4)[:, 0, 0], p4.view(-(-r // 4), -(-c // 4), 4)[:, -1, 0])
    counts = [lt["pool4"], 1056, 1056]
    prompt = f.prompt(msgs, enc, counts, generation=True)
    full = f.prompt(msgs + [tgt], enc, counts, generation=False)
    assert full.startswith(prompt) and full[len(prompt):].startswith("<function=act>")
    assert prompt.endswith("<|im_assistant|>assistant<|im_middle|>") and prompt.count("<|media_start|>") == 3
    ids = f.tokenizer()(prompt, add_special_tokens=False).input_ids
    assert ids.count(f.image_token_id) == sum(counts)
    tgt_ids = f.tokenizer()(full[len(prompt):], add_special_tokens=False).input_ids
    assert tgt_ids[-1] == f.tokenizer().convert_tokens_to_ids("<|im_end|>")
    items = D.history_items(rec, 2, lambda s: len(f.tokenizer()(s, add_special_tokens=False).input_ids), 12, family=f)
    assert items[0]["level_tokens"] == lt
    import re
    rx = f.lora_regex((25, 26))
    assert all(re.fullmatch(rx, f"vision_tower.encoder.blocks.26.{m}") for m in ("wqkv", "wo", "mlp.fc0", "mlp.fc1"))
    assert not re.fullmatch(rx, "vision_tower.encoder.blocks.6.wqkv") and not re.fullmatch(rx, "language_model.model.layers.26.mlp.experts.0.gate_proj")
