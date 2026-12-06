"""PVM v1 trainer: one sample = one decision step with a legal compression
state; loss = frozen Qwen3-VL's NLL of the reference action, gradients into the encoder only.

Per sample:
  1. decode the screenshots the step needs (retired ones -> encoder input; recent + current -> real images);
  2. frozen vision tower features for all of them (no grad);
  3. encoder on each retired screenshot (base + DeepStack concatenated) -> 64 memory positions, cut to its k
     (k = 0: text record only, no memory image);
  4. prompt: system + task, then per past step its observation (memory or real image) and the action taken,
     then the current screen; the target is the reference action as an `act` tool call;
  5. forward with `inject_images`, loss on the target tokens only, backward, step.

Known gaps (v1 TODO, listed in plan.md): the prompt layout is a simplified version of the evaluation
harness's (OpenHands) layout; the text record is empty until the OCR step is chosen (= the "no text" arm).
"""
from __future__ import annotations

import io
import json
import random

import torch

from vagent.pvm.encoder import PVMEncoder, grid_for
from vagent.pvm.reader import expand_image_pads, inject_images, mm_token_type_ids, real_features

SYSTEM = ("You are a mobile GUI agent operating an Android phone. Each turn, call the tool `act` exactly once "
          "with one action; coordinates are 0-1000 relative ((0,0) = top-left). Earlier screens may appear "
          "as compressed memories.")
MAXPIX, MINPIX = 1003520, 3136


def target_text(action: dict) -> str:
    return "<tool_call>\n" + json.dumps({"name": "act", "arguments": action}, ensure_ascii=False) + "\n</tool_call>"


def build_messages(goal: str, actions: list, sample: dict, texts: dict | None = None,
                   prompt: bool = False) -> tuple[list, list]:
    """Chat messages with one image placeholder per shown image, and the image plan in prompt order:
    ("mem", step, k) or ("real", step). texts: step -> short text record (may be empty)."""
    texts = texts or {}
    t, ks = sample["t"], dict(zip(sample["retired"], sample["ks"]))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": [{"type": "text", "text": f"Task: {goal}"}]}]
    plan = []
    if prompt:   # shared learned prompt, present in EVERY condition (memory, removed, full screenshots)
        msgs[1]["content"].append({"type": "image"})
        plan.append(("prompt",))
    for j in range(t):
        if j in ks:
            content = [{"type": "text", "text": f"[earlier screen, step {j}]" + (f" {texts[j]}" if texts.get(j) else "")}]
            if ks[j] > 0:
                content.append({"type": "image"})
                plan.append(("mem", j, ks[j]))
        else:
            content = [{"type": "text", "text": f"[screen, step {j}]"}, {"type": "image"}]
            plan.append(("real", j))
        msgs.append({"role": "user", "content": content})
        msgs.append({"role": "assistant", "content": target_text(actions[j])})
    msgs.append({"role": "user", "content": [{"type": "text", "text": f"[current screen, step {t}]"}, {"type": "image"}]})
    plan.append(("real", t))
    return msgs, plan


def _thumb(png: bytes, tokens: int) -> bytes:
    """The image resized (aspect kept) to about `tokens` merged tokens, as in history_text_thumb / svqa_signal."""
    from PIL import Image

    from vagent.memory.history_text_thumb import thumb_size
    im = Image.open(io.BytesIO(png)).convert("RGB")
    buf = io.BytesIO()
    im.resize(thumb_size(*im.size, tokens), Image.LANCZOS).save(buf, format="PNG")
    return buf.getvalue()


class PVMTrainer:
    def __init__(self, reader, processor, encoder: PVMEncoder, lr: float = 2e-4, device="cuda", dtype=torch.bfloat16,
                 prompt_len: int = 0):
        """prompt_len > 0: a shared learned prompt (prompt_len positions, same layout as memories) is put in every
        prompt and trained with the encoder, so a memory can only gain through screenshot CONTENT - without
        it the encoder learns a soft prompt (G2 pilot: other-episode memories scored like the right ones)."""
        self.reader, self.proc, self.enc = reader, processor, encoder
        self.prompt = None
        if prompt_len:
            from vagent.pvm.encoder import grid_for
            grid_for(prompt_len)   # must be a valid grid size
            d = encoder.heads[0].out_features * len(encoder.heads)
            self.prompt = torch.nn.Parameter(torch.randn(prompt_len, d, device=device) * 0.02)
        self.device, self.dtype = device, dtype
        self.image_token_id = reader.config.image_token_id
        params = [p for p in encoder.parameters() if p.requires_grad] + ([self.prompt] if self.prompt is not None else [])
        self.opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        for p in reader.parameters():
            p.requires_grad_(False)

    def _pixels(self, png_list):
        from PIL import Image
        ip = self.proc.image_processor
        ip.max_pixels, ip.min_pixels = MAXPIX, MINPIX
        imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in png_list]
        enc = ip(images=imgs, return_tensors="pt")
        return enc["pixel_values"].to(self.device), enc["image_grid_thw"].to(self.device)

    def loss(self, ep, sample, texts=None, mem_ep=None, content_only: bool = False) -> torch.Tensor:
        """mem_ep: CONTROL - encode the retired screens from another episode (same step indices, cycled), to
        separate memory content from a learned soft-prompt effect. content_only: loss over the tokens of the
        action's values (type, coordinates, text) instead of the whole tool-call string."""
        if hasattr(ep, "messages"):   # documents (data_slidevqa.DeckQA): own prompt layout and target
            msgs, plan = ep.messages(sample, texts, prompt=self.prompt is not None)
        else:
            msgs, plan = build_messages(ep.goal, ep.actions, sample, texts, prompt=self.prompt is not None)
        steps = sorted({p[1] for p in plan if p[0] != "prompt"})
        src = {s: ep.screenshots[s] for s in steps}
        for p in plan:
            if p[0] == "thumb":   # baseline: the page itself, downscaled to about p[2] tokens
                src[p[1]] = _thumb(src[p[1]], p[2])
        if mem_ep is not None:
            for p in plan:
                if p[0] == "mem":
                    src[p[1]] = mem_ep.screenshots[p[1] % len(mem_ep.screenshots)]
        pv, grid = self._pixels([src[s] for s in steps])
        feats = dict(zip(steps, real_features(self.reader, pv, grid)))
        grid_of = dict(zip(steps, grid.tolist()))
        items, counts, grids = [], [], []
        mem_steps = [p[1] for p in plan if p[0] == "mem"]
        if mem_steps:   # one encoder call for all memories of this sample (padded batch)
            vis = [torch.cat([feats[s][0]] + list(feats[s][1]), -1) for s in mem_steps]
            n = max(v.shape[0] for v in vis)
            batch = torch.zeros(len(vis), n, vis[0].shape[-1], device=self.device, dtype=vis[0].dtype)
            mask = torch.zeros(len(vis), n, dtype=torch.bool, device=self.device)
            for i, v in enumerate(vis):
                batch[i, :v.shape[0]], mask[i, :v.shape[0]] = v, True
            z_all = dict(zip(mem_steps, self.enc(batch.float(), vis_mask=mask).to(self.dtype)))
        for p in plan:
            if p[0] == "prompt":
                n = self.prompt.shape[0]
                items.append(("mem", (self.prompt * self.enc.out_scale).to(self.dtype)))
                counts.append(n)
                grids.append(list(grid_for(n)))
                continue
            if p[0] in ("real", "thumb"):
                items.append(("real", feats[p[1]]))
                g = grid_of[p[1]]
                counts.append(g[0] * g[1] * g[2] // 4)
                grids.append(g)
            else:
                k = p[2]
                items.append(("mem", z_all[p[1]][:k]))
                counts.append(k)
                grids.append(list(grid_for(k)))
        tok = self.proc.tokenizer
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompt = expand_image_pads(prompt, counts)
        tgt = (ep.target(sample) if hasattr(ep, "target") else target_text(ep.actions[sample["t"]])) + "<|im_end|>"
        p_ids = tok(prompt, add_special_tokens=False, return_tensors="pt").input_ids
        t_ids = tok(tgt, add_special_tokens=False, return_tensors="pt").input_ids
        ids = torch.cat([p_ids, t_ids], 1).to(self.device)
        n_t = t_ids.shape[1]
        dummy = torch.zeros(1, 1, device=self.device)        # get_image_features is replaced; pixel_values unused
        with inject_images(self.reader, items):
            # logits only for the positions that predict the target (n_t + 1 last positions): full-vocabulary
            # logits over an 8K-token prompt are ~5-14 GB and caused OOM retries in the first G2 run
            out = self.reader(input_ids=ids, pixel_values=dummy,
                              image_grid_thw=torch.tensor(grids, device=self.device),
                              mm_token_type_ids=mm_token_type_ids(ids, self.image_token_id),
                              logits_to_keep=n_t + 1)
        logits = out.logits[:, :-1].float()                   # position i predicts token i + 1
        tgt_ids = ids[:, -n_t:]
        if not content_only or hasattr(ep, "target"):   # a document answer is all content
            return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_ids.reshape(-1))
        keep = self._content_mask(ep.actions[sample["t"]], tgt_ids[0]).to(self.device)
        if keep.sum() == 0:
            keep[:] = True
        return torch.nn.functional.cross_entropy(logits[0][keep], tgt_ids[0][keep])

    def _content_mask(self, action: dict, tgt_ids: torch.Tensor) -> torch.Tensor:
        """True for target tokens that belong to the action's VALUES (not keys, braces or the tool-call frame)."""
        tok = self.proc.tokenizer
        pieces = [tok.decode([int(t)]) for t in tgt_ids]
        text, spans, pos = "", [], 0
        for pc in pieces:
            spans.append((pos, pos + len(pc)))
            pos += len(pc)
            text += pc
        vals = [json.dumps(v, ensure_ascii=False).strip('"') for v in action.values()]
        hit = [False] * len(pieces)
        start = text.find('"arguments"')
        for v in vals:
            if not v:
                continue
            i = text.find(v, max(start, 0))
            if i < 0:
                continue
            for k, (a, b) in enumerate(spans):
                if a < i + len(v) and b > i:
                    hit[k] = True
        return torch.tensor(hit)

    def step(self, ep, sample, texts=None, content_only: bool = False) -> float:
        self.enc.train()
        # HF applies gradient checkpointing only in training mode (`if self.gradient_checkpointing and
        # self.training`); in eval mode every layer's activations were kept and G2 v2 ran out of memory on an
        # 80 GB H100. Qwen3-VL has attention dropout 0, so train mode changes nothing else.
        self.reader.train()
        self.opt.zero_grad(set_to_none=True)
        try:
            loss = self.loss(ep, sample, texts, content_only=content_only)
            loss.backward()
        finally:
            self.reader.eval()
        torch.nn.utils.clip_grad_norm_(list(self.enc.parameters()) + ([self.prompt] if self.prompt is not None else []), 1.0)
        self.opt.step()
        return float(loss.detach())
