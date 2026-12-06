"""Vision LoRA for Qwen3-VL (v9, 2026-10-27; vision_training_protocol "Parameter boundary").

Only LoRA modules in the declared last vision blocks are trainable (default zero-based 23-26 of the 27-block
Qwen3-VL-8B tower: the final stream and DeepStack tap 24 are adapted, taps 8 / 16 are not). Base vision weights,
the mergers and the language decoder stay frozen; they remain in the differentiable path (input gradients).
peft injects the adapters in place (the model object keeps its class, so vagent.pvm.reader.inject_images and the
HF forward work unchanged). `merge_into_base` folds the adapters into the weights for serving (vLLM loads the
merged checkpoint like the original).
"""
from __future__ import annotations

import re

import torch
from torch import nn

DEFAULT_BLOCKS = (23, 24, 25, 26)
TARGETS = ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2")


def target_regex(blocks=DEFAULT_BLOCKS, targets=TARGETS) -> str:
    b = "|".join(str(i) for i in blocks)
    t = "|".join(re.escape(x) for x in targets)
    return rf".*visual\.blocks\.({b})\.({t})"


def attach_vision_lora(model, blocks=DEFAULT_BLOCKS, r: int = 16, alpha: int = 32, dropout: float = 0.05,
                       targets=TARGETS, regex: str | None = None):
    """Freeze everything, inject LoRA into the target modules, return the config and the trainable parameters.
    `regex` names the target modules of another reader family (vagent.vision.families); default: Qwen3-VL blocks."""
    from peft import LoraConfig, inject_adapter_in_model
    for p in model.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=regex or target_regex(blocks, targets),
                     bias="none")
    inject_adapter_in_model(cfg, model)
    params = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in params:
        p.requires_grad_(True)
    return cfg, params


def lora_state_dict(model) -> dict:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}


def load_lora_state_dict(model, sd: dict) -> None:
    own = dict(model.named_parameters())
    missing = [n for n in sd if n not in own]
    if missing:
        raise KeyError(f"LoRA state has {len(missing)} unknown parameters, e.g. {missing[0]}")
    with torch.no_grad():
        for n, v in sd.items():
            own[n].copy_(v.to(own[n].dtype))


def trainable_report(model) -> dict:
    tot = sum(p.numel() for p in model.parameters())
    tr = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    return {"trainable": sum(k for _, k in tr), "total": tot, "n_tensors": len(tr),
            "modules": sorted({n.rsplit(".lora_", 1)[0] for n, _ in tr})}


def merge_into_base(model) -> int:
    """Fold every LoRA layer into its base Linear and put the base Linear back; returns the number merged."""
    from peft.tuners.lora import LoraLayer
    n = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoraLayer):
            mod.merge()
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, mod.get_base_layer())
            n += 1
    return n


def lora_grad_norm(params) -> float:
    """L2 norm of the LoRA gradients; 0.0 when no LoRA parameter received a gradient (a state with zero
    images never reaches the vision tower, so the step is a no-op for the adapter; AdamW skips None grads)."""
    sq = [(p.grad.float() ** 2).sum() for p in params if p.grad is not None]
    return float(torch.sqrt(torch.stack(sq).sum())) if sq else 0.0


def is_lora_module(mod: nn.Module) -> bool:
    return any("lora_" in n for n, _ in mod.named_parameters(recurse=False)) or hasattr(mod, "lora_A")
