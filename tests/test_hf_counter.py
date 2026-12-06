"""HFCounter needs the model's processor; runs only when VAGENT_HF_MODEL points to a local/HF model
(e.g. Qwen/Qwen3-VL-8B-Instruct). On the server, scripts/healthcheck.py is the real check."""
import os

import pytest
from PIL import Image

MODEL = os.environ.get("VAGENT_HF_MODEL")


@pytest.mark.skipif(not MODEL, reason="set VAGENT_HF_MODEL to run")
def test_hf_counter_image_tokens_match_qwen_rule():
    from vagent.core.vision import qwen_image_tokens
    from vagent.profiling.counters import HFCounter
    c = HFCounter(MODEL, min_pixels=3136, max_pixels=1003520)
    img = Image.new("RGB", (640, 480))
    patch = c.proc.image_processor.patch_size
    assert c.image(img) == qwen_image_tokens(640, 480, patch, c.merge_size, 3136, 1003520)
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "hi"}]}]
    assert c.prompt_total(msgs, None, [c.image(img)]) > c.image(img)
