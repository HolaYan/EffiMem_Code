"""A tiny, randomly initialised Qwen3-VL (+ byte-level tokenizer and a Qwen-style chat template) for CPU tests of
vagent/k16r. No download: everything is built locally. Same interfaces as the real Qwen/Qwen3-VL-8B-Instruct
(4-stream visual features = base + 3 DeepStack levels, M-RoPE, <|image_pad|> expansion), only small sizes."""
from __future__ import annotations

import types

import torch

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
            "<|video_pad|>"]

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{% if m['content'] is string %}{{ m['content'] }}"
    "{% else %}{% for c in m['content'] %}{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% elif c['type'] == 'text' %}{{ c['text'] }}{% endif %}{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(sorted(alphabet))}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tk.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    tok.add_special_tokens({"additional_special_tokens": SPECIALS})
    tok.chat_template = CHAT_TEMPLATE
    return tok


def image_processor(min_pixels: int = 16384, max_pixels: int = 1003520):
    from transformers import Qwen2VLImageProcessor
    return Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2,
                                 size={"shortest_edge": min_pixels, "longest_edge": max_pixels},
                                 image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])


def processor(**kw):
    return types.SimpleNamespace(tokenizer=tokenizer(), image_processor=image_processor(**kw))


def model(tok=None, layers: int = 4, hidden: int = 64, seed: int = 0):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    tok = tok or tokenizer()
    ids = {t: tok.convert_tokens_to_ids(t) for t in SPECIALS}
    cfg = Qwen3VLConfig(
        text_config=dict(vocab_size=len(tok), hidden_size=hidden, intermediate_size=2 * hidden,
                         num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         max_position_embeddings=32768, rope_parameters={"rope_type": "default", "rope_theta": 5e6,
                                                                          "mrope_section": [2, 3, 3], "mrope_interleaved": True},
                         tie_word_embeddings=False),
        vision_config=dict(depth=4, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=hidden,
                           patch_size=16, spatial_merge_size=2, temporal_patch_size=2, deepstack_visual_indexes=[1, 2, 3],
                           num_position_embeddings=2304),
        image_token_id=ids["<|image_pad|>"], video_token_id=ids["<|video_pad|>"],
        vision_start_token_id=ids["<|vision_start|>"], vision_end_token_id=ids["<|vision_end|>"])
    torch.manual_seed(seed)
    m = Qwen3VLForConditionalGeneration(cfg).eval()
    m.generation_config.eos_token_id = ids["<|im_end|>"]
    m.generation_config.pad_token_id = ids["<|endoftext|>"]
    return m


def png(w: int, h: int, seed: int) -> bytes:
    import io

    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()
