"""Trainer for compression-conditioned vision LoRA (v9, 2026-10-27; eq. historytrain of the draft).

Per decision point (record, t, levels): the images shown with visual content (history at full / pool2 / pool4 and
the current screen) go through the vision tower in ONE forward (with gradient when LoRA is attached), pooled
levels are reduced with the fixed operator, everything is injected into the frozen decoder in the images' own
slots (vagent.pvm.reader.inject_images), and the loss is the token-normalized NLL of the reference target. Text
and placeholder items have no visual gradient path; the trainer reports how many visual history items each
sample retained and the LoRA gradient norm.
"""
from __future__ import annotations

import io
import time
from contextlib import nullcontext

import torch

from vagent.pvm.reader import expand_image_pads, inject_images, mm_token_type_ids
from vagent.vision.data import HistRecord, build_messages, gui_tools
from vagent.vision.lora import lora_grad_norm
from vagent.vision.pooling import VISUAL_LEVELS, pool_image

MAXPIX, MINPIX = 1003520, 3136


def vision_features(model, pixel_values: torch.Tensor, grid_thw: torch.Tensor):
    """Vision tower -> per image (base [n, d], [deepstack_i [n, d]]); gradient flows if enabled by the caller."""
    inner = model.model if hasattr(model, "model") and hasattr(model.model, "visual") else model
    out = inner.visual(pixel_values.to(inner.visual.dtype), grid_thw=grid_thw, return_dict=True)
    sizes = (grid_thw.prod(-1) // inner.visual.spatial_merge_size ** 2).tolist()
    bases = torch.split(out.pooler_output, sizes)
    deeps = [torch.split(d, sizes) for d in out.deepstack_features]
    return [(bases[i], [d[i] for d in deeps]) for i in range(len(sizes))]


class HistTrainer:
    def __init__(self, model, processor, params=None, lr: float = 1e-4, weight_decay: float = 0.0,
                 device="cuda", dtype=torch.bfloat16, full_text: bool = False, tools: bool = True,
                 family=None, tool_mode: str = "native"):
        """`family` (vagent.vision.families, v12): another reader's tiling / pooling / prompt / forward; None = the
        Qwen3-VL path below. `tool_mode` text renders OpenHands in-context function calling (as those readers are served)."""
        self.model, self.proc = model, processor
        self.family, self.tool_mode = family, tool_mode
        self.tok = getattr(processor, "tokenizer", processor)
        self.params = list(params or [])
        self.device, self.dtype, self.full_text, self.tools = device, dtype, bool(full_text), bool(tools)
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=weight_decay) if self.params else None
        if family is None:
            self.image_token_id = model.config.image_token_id
            self.merge = int(getattr(model.config.vision_config, "spatial_merge_size", 2))

    # ---- inputs ----------------------------------------------------------------------------------
    def _pixels(self, images: list):
        from PIL import Image
        ip = self.proc.image_processor
        ip.max_pixels, ip.min_pixels = MAXPIX, MINPIX
        ims = [Image.open(io.BytesIO(b) if isinstance(b, (bytes, bytearray)) else b).convert("RGB") for b in images]
        enc = ip(images=ims, return_tensors="pt")
        return enc["pixel_values"].to(self.device), enc["image_grid_thw"].to(self.device)

    def count_text(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False).input_ids)

    def build_family(self, rec: HistRecord, t: int, levels: list[str], grad: bool):
        """Other reader families: ids, target length, injected visual tokens [n, d_llm] (or None), info."""
        fam = self.family
        msgs, plan, tgt = build_messages(rec, t, levels, self.full_text, tool_mode=self.tool_mode)
        feats, counts, enc = [], [], None
        if plan:
            enc = fam.pixels([rec.image_bytes(j) for _l, j in plan])
            with torch.set_grad_enabled(grad):
                per = fam.encode(self.model, enc, self.device, self.dtype)
            for i, ((level, _j), (f, n)) in enumerate(zip(plan, per)):
                if level != "full":
                    f = fam.pool(f, n, level, layout=enc.layout[i])
                feats.append(f)
                counts.append(int(f.shape[0]))
        prompt = fam.prompt(msgs, enc, counts, generation=True)
        full = fam.prompt(msgs + [tgt], enc, counts, generation=False)
        assert full.startswith(prompt), "chat template: the generation prompt is not a prefix of the full turn"
        p_ids = self.tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        t_ids = self.tok(full[len(prompt):], add_special_tokens=False, return_tensors="pt").input_ids
        ids = torch.cat([p_ids, t_ids], 1).to(self.device)
        info = {"prompt_tokens": int(p_ids.shape[1]), "target_tokens": int(t_ids.shape[1]),
                "n_images": len(plan), "visual_tokens": int(sum(counts)),
                "n_visual_history": sum(1 for l in levels if l in VISUAL_LEVELS)}
        return ids, int(t_ids.shape[1]), (torch.cat(feats) if feats else None), info

    def build(self, rec: HistRecord, t: int, levels: list[str], grad: bool):
        """ids, target length, injected items, grids, info (Qwen3-VL path)."""
        msgs, plan, _tgt = build_messages(rec, t, levels, self.full_text)
        imgs = [rec.image_bytes(j) if isinstance(rec.images[j], (bytes, bytearray)) else rec.images[j] for _, j in plan]
        feats, grid_l = [], []
        if imgs:   # a document decision after a text-only history has no image at all
            pv, grid = self._pixels(imgs)
            with torch.set_grad_enabled(grad):
                feats = vision_features(self.model, pv, grid)
            grid_l = grid.tolist()
        items, counts, grids = [], [], []
        for (level, j), (base, deeps), g in zip(plan, feats, grid_l):
            if level != "full":
                base, deeps, g = pool_image(base, deeps, g, level, self.merge)
            items.append(("real", (base, deeps)))
            counts.append(base.shape[0])
            grids.append(list(g))
        tok = self.proc.tokenizer
        kw = {"tools": gui_tools()} if (self.tools and rec.kind == "gui") else {}
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        prompt = expand_image_pads(prompt, counts)
        tgt = rec.target_text(t) + "<|im_end|>"
        p_ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        t_ids = tok(tgt, add_special_tokens=False, return_tensors="pt").input_ids
        ids = torch.cat([p_ids, t_ids], 1).to(self.device)
        info = {"prompt_tokens": int(p_ids.shape[1]), "target_tokens": int(t_ids.shape[1]),
                "n_images": len(plan), "visual_tokens": int(sum(counts)),
                "n_visual_history": sum(1 for l in levels if l in VISUAL_LEVELS)}
        return ids, int(t_ids.shape[1]), items, grids, info

    def loss(self, rec: HistRecord, t: int, levels: list[str], grad: bool = False):
        if self.family is not None:
            ids, n_t, feats, info = self.build_family(rec, t, levels, grad)
            with torch.set_grad_enabled(grad):
                logits = self.family.forward(self.model, ids, feats, n_t + 1)[:, :-1].float()
        else:
            ids, n_t, items, grids, info = self.build(rec, t, levels, grad)
            kw = {}
            if items:
                kw = {"pixel_values": torch.zeros(1, 1, device=self.device),
                      "image_grid_thw": torch.tensor(grids, device=self.device)}
            with torch.set_grad_enabled(grad), (inject_images(self.model, items) if items else nullcontext()):
                out = self.model(input_ids=ids, mm_token_type_ids=mm_token_type_ids(ids, self.image_token_id),
                                 logits_to_keep=n_t + 1, **kw)
            logits = out.logits[:, :-1].float()
        tgt = ids[:, -n_t:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        return loss, info

    def step(self, rec: HistRecord, t: int, levels: list[str]) -> dict:
        assert self.opt is not None, "no trainable parameters"
        self.model.train()   # HF applies gradient checkpointing only in training mode
        t0 = time.time()
        loss, info = self.loss(rec, t, levels, grad=True)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = lora_grad_norm(self.params)
        self.opt.step()
        self.model.eval()
        return {"loss": float(loss.detach()), "grad_norm": gn, "s": time.time() - t0, **info}

    @torch.no_grad()
    def eval_loss(self, rec: HistRecord, t: int, levels: list[str]) -> tuple[float, dict]:
        self.model.eval()
        loss, info = self.loss(rec, t, levels, grad=False)
        return float(loss), info
