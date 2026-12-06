"""Merge a trained vision LoRA into the base weights and save an HF checkpoint for vLLM (v9, 2026-10-27).

    python -m vagent.vision.merge --adapter runs/vision/atm_B/adapter.pt --out runs/vision/atm_B_merged
Runs on CPU (8B bf16 ~ 17 GB RAM). The LoRA scope/rank must match the training run (same defaults as run_train).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from vagent.vision.lora import attach_vision_lora, load_lora_state_dict, merge_into_base, trainable_report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--lora-blocks", default="23,24,25,26")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    a = ap.parse_args(argv)
    from transformers import AutoModelForImageTextToText, AutoProcessor
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).eval()
    proc = AutoProcessor.from_pretrained(a.model)
    blocks = tuple(int(x) for x in a.lora_blocks.split(","))
    attach_vision_lora(model, blocks, r=a.rank, alpha=a.alpha, dropout=0.0)
    sd = torch.load(a.adapter, map_location="cpu")
    load_lora_state_dict(model, sd)
    rep = trainable_report(model)
    n = merge_into_base(model)
    out = Path(a.out)
    model.save_pretrained(out)
    proc.save_pretrained(out)
    (out / "merge_info.json").write_text(json.dumps({"adapter": a.adapter, "model": a.model, "blocks": blocks, "rank": a.rank,
                                                     "alpha": a.alpha, "n_merged": n, "lora_tensors": len(sd),
                                                     "lora_params": rep["trainable"], "s": time.time() - t0}, indent=1))
    print(f"merged {n} layers ({len(sd)} LoRA tensors) -> {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
