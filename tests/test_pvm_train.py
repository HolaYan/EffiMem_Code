"""PVM trainer end to end on CPU: tiny random Qwen3-VL reader, real Qwen processor, synthetic episode.
The loss is finite, depends on the memory budget, and goes down when fitting one sample (encoder only)."""
from __future__ import annotations

import io
import os
import random

import pytest
import torch

pytest.importorskip("transformers")

from tests.test_pvm_reader import tiny  # noqa: E402
from vagent.pvm.data_androidcontrol import Episode  # noqa: E402
from vagent.pvm.encoder import PVMEncoder  # noqa: E402
from vagent.pvm.train import PVMTrainer, build_messages  # noqa: E402


def _png(seed, size=(96, 192)):
    from PIL import Image
    rng = random.Random(seed)
    im = Image.new("RGB", size, (rng.randrange(256), rng.randrange(256), rng.randrange(256)))
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def _episode():
    acts = [{"action": "tap", "x": 100 * i, "y": 500} for i in range(5)] + [{"action": "FINISH"}]
    return Episode(1, "Open the settings", [_png(i) for i in range(6)], [(96, 192)] * 6, acts)


def test_messages_plan():
    ep = _episode()
    msgs, plan = build_messages(ep.goal, ep.actions, {"t": 5, "retired": [0, 1, 2], "recent": [3, 4], "ks": [0, 8, 16]})
    assert plan == [("mem", 1, 8), ("mem", 2, 16), ("real", 3), ("real", 4), ("real", 5)]   # k = 0: text only
    assert sum(1 for m in msgs if m["role"] == "assistant") == 5


@pytest.mark.skipif(not os.environ.get("HF_HOME"), reason="needs the cached Qwen processor (set HF_HOME)")
def test_trainer_fits_one_sample():
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
    reader = tiny()
    n_paths = 1 + len(reader.config.vision_config.deepstack_visual_indexes)
    torch.manual_seed(0)
    enc = PVMEncoder(d_in=n_paths * 64, d_txt=64, d=32, heads=4, mlp=64, n_paths=n_paths, d_out=64)
    tr = PVMTrainer(reader, proc, enc, lr=3e-3, device="cpu", dtype=torch.float32)
    ep = _episode()
    s = {"t": 5, "retired": [0, 1, 2], "recent": [3, 4], "ks": [8, 16, 32]}
    with torch.no_grad():
        l8 = tr.loss(ep, {**s, "ks": [8, 8, 8]})
        l32 = tr.loss(ep, s)
    assert torch.isfinite(l8) and torch.isfinite(l32) and float(l8) != float(l32)
    losses = [tr.step(ep, s) for _ in range(12)]
    assert losses[-1] < losses[0], losses
    assert all(p.grad is None for p in reader.parameters())


@pytest.mark.skipif(not os.environ.get("HF_HOME"), reason="needs the cached Qwen processor (set HF_HOME)")
def test_shared_prompt_is_in_every_condition():
    """The shared prompt is trained in the 'removed' condition too, so memories can only win through content."""
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
    reader = tiny()
    n_paths = 1 + len(reader.config.vision_config.deepstack_visual_indexes)
    torch.manual_seed(0)
    enc = PVMEncoder(d_in=n_paths * 64, d_txt=64, d=32, heads=4, mlp=64, n_paths=n_paths, d_out=64)
    tr = PVMTrainer(reader, proc, enc, lr=3e-3, device="cpu", dtype=torch.float32, prompt_len=8)
    ep = _episode()
    drop = {"t": 5, "retired": [0, 1, 2], "recent": [3, 4], "ks": [0, 0, 0]}
    msgs, plan = build_messages(ep.goal, ep.actions, drop, prompt=True)
    assert plan[0] == ("prompt",)
    loss = tr.loss(ep, drop)
    loss.backward()
    assert tr.prompt.grad is not None and tr.prompt.grad.abs().sum() > 0
    c = tr.loss(ep, drop, content_only=True)
    assert torch.isfinite(c)
