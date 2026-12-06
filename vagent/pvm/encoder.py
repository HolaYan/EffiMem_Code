"""PVM encoder.

A retired observation is encoded ONCE into 64 ordered memory positions; budgets 8 / 16 / 32 / 64 are
output-side prefixes of that single encoding (never a re-run with fewer queries).

Input (all from the frozen backbone, nothing about the future):
  vis   [B, N, D_in]   the observation's visual features as Qwen3-VL produces them for the LLM:
                       base + 3 DeepStack levels concatenated, D_in = 4 x 4096 (padded, `vis_mask`)
  txt   [B, L, D_txt]  frozen LLM token embeddings of the short text record T_i (padded, `txt_mask`)
Output:
  Z     [B, 64, 4 x 4096]  same layout as Qwen3-VL image embeddings (base + 3 DeepStack slots), so the
                       server can take them as `image_embeds` (see `grid_for`).

Ordering: the 64 queries form groups GROUPS = (8, 8, 16, 32). In query self-attention a query attends
only to queries of its own and earlier groups; cross-attention and the MLP act per query. Hence the
first 8 / 16 / 32 outputs do not depend on later queries: truncating the output gives exactly what a
shorter encoding would, so one encoding serves every budget (tested in tests/test_pvm_encoder.py).
"""
from __future__ import annotations

import torch
from torch import nn

GROUPS = (8, 8, 16, 32)
LEVELS = (8, 16, 32, 64)                 # supported budgets = group boundaries
N_PATHS, D_LLM = 4, 4096                 # Qwen3-VL-8B: base + 3 DeepStack levels, hidden 4096


def group_causal_mask(groups=GROUPS) -> torch.Tensor:
    """[Q, Q] bool, True = may NOT attend (torch convention): query i sees j iff group(j) <= group(i)."""
    gid = torch.cat([torch.full((g,), k) for k, g in enumerate(groups)])
    return gid[None, :] > gid[:, None]


def grid_for(k: int, merge: int = 2) -> tuple[int, int, int]:
    """An image_grid_thw (t, h, w) whose merged token count is k (for passing memories as image_embeds)."""
    a = 1 << (int(k).bit_length() - 1) // 2       # a * b = k with a <= b, both powers of two
    b = k // a
    assert a * b == k, k
    return 1, merge * a, merge * b


class _Block(nn.Module):
    def __init__(self, d: int, heads: int, mlp: int):
        super().__init__()
        self.n1, self.self_attn = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2, self.cross = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, batch_first=True)
        self.n3, self.mlp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Linear(mlp, d))

    def forward(self, q, kv, kv_pad, qmask):
        h = self.n1(q)
        q = q + self.self_attn(h, h, h, attn_mask=qmask, need_weights=False)[0]
        q = q + self.cross(self.n2(q), kv, kv, key_padding_mask=kv_pad, need_weights=False)[0]
        return q + self.mlp(self.n3(q))


class PVMEncoder(nn.Module):
    def __init__(self, d_in: int = N_PATHS * D_LLM, d_txt: int = D_LLM, d: int = 512, layers: int = 2,
                 heads: int = 8, mlp: int = 2048, groups=GROUPS, n_paths: int = N_PATHS, d_out: int = D_LLM,
                 out_scale: float = 1.0):
        super().__init__()
        self.groups, self.n_q = tuple(groups), sum(groups)
        self.queries = nn.Parameter(torch.randn(self.n_q, d) * 0.02)
        self.vis_in = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.txt_in = nn.Sequential(nn.LayerNorm(d_txt), nn.Linear(d_txt, d))
        self.type_emb = nn.Parameter(torch.zeros(2, d))           # 0 = visual key, 1 = text key
        self.blocks = nn.ModuleList(_Block(d, heads, mlp) for _ in range(layers))
        self.out_norm = nn.LayerNorm(d)
        self.heads = nn.ModuleList(nn.Linear(d, d_out) for _ in range(n_paths))   # base + DeepStack slots
        self.out_scale = nn.Parameter(torch.tensor(float(out_scale)))
        self.register_buffer("qmask", group_causal_mask(self.groups), persistent=False)

    def forward(self, vis, vis_mask=None, txt=None, txt_mask=None) -> torch.Tensor:
        """vis [B,N,D_in], vis_mask [B,N] True = valid; txt [B,L,D_txt] or None. -> [B, 64, n_paths*d_out]."""
        B = vis.shape[0]
        kv = [self.vis_in(vis) + self.type_emb[0]]
        pad = [~vis_mask if vis_mask is not None else torch.zeros(vis.shape[:2], dtype=torch.bool, device=vis.device)]
        if txt is not None and txt.shape[1] > 0:
            kv.append(self.txt_in(txt) + self.type_emb[1])
            pad.append(~txt_mask if txt_mask is not None else torch.zeros(txt.shape[:2], dtype=torch.bool, device=txt.device))
        kv, pad = torch.cat(kv, 1), torch.cat(pad, 1)
        q = self.queries[None].expand(B, -1, -1)
        for blk in self.blocks:
            q = blk(q, kv, pad, self.qmask)
        h = self.out_norm(q)
        return torch.cat([head(h) for head in self.heads], dim=-1) * self.out_scale

    @staticmethod
    def truncate(z: torch.Tensor, k: int) -> torch.Tensor:
        """Output-side prefix: the budget-k memory of an already computed encoding."""
        if k not in LEVELS:
            raise ValueError(f"PVM supports k in {LEVELS}, got {k}")
        return z[:, :k]
