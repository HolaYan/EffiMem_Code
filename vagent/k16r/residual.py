"""ThumbResidual: the k16R compressor (docs/compact-visual-memory-method.md §2; paper Eq. 9 setting).

    q  = Linear(LN(k16),    D -> d) + type_emb[0]           type_emb initialised to 0
    kv = Linear(LN(native), D -> d) + type_emb[1]
    2 x _Block(d, heads=8, mlp=2048, GELU, pre-LN, nn.MultiheadAttention batch_first)   (vagent/pvm/encoder.py)
        q += SelfAttn(LN q); q += CrossAttn(LN q, kv); q += MLP(LN q)     (kv is not normalised again)
    delta = Linear(LN(q), d -> D), weight and bias initialised to 0          -> at init k16R == k16 exactly
    out = k16 + alpha * delta, alpha = 1; delta is computed in fp32 and cast to the features' dtype before the add

Cross-attention covers ALL native tokens of the page (no locality mask, local_radius=None). One module is shared by
all pages. Native features are only needed when a page retires; afterwards only the 16 output tokens are kept.

full-R (the matched-training control): the same module with the page's native tokens as queries AND keys
(`forward(native, native)`), so the student is "full" plus a residual and equals the teacher at init.
"""
from __future__ import annotations

import torch
from torch import nn

from vagent.pvm.encoder import _Block

D_FEAT = 4 * 4096


class ThumbResidual(nn.Module):
    def __init__(self, d_in: int = D_FEAT, d: int = 512, layers: int = 2, heads: int = 8, mlp: int = 2048,
                 alpha: float = 1.0):
        super().__init__()
        self.q_in = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.kv_in = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.type_emb = nn.Parameter(torch.zeros(2, d))
        self.blocks = nn.ModuleList(_Block(d, heads, mlp) for _ in range(layers))
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d_in)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.alpha = float(alpha)
        self.config = dict(d_in=d_in, d=d, layers=layers, heads=heads, mlp=mlp, alpha=alpha)

    def delta(self, q_feats: torch.Tensor, kv_feats: torch.Tensor, kv_mask: torch.Tensor | None = None) -> torch.Tensor:
        """q_feats [B, Q, D], kv_feats [B, N, D] (kv_mask [B, N] True = valid) -> delta [B, Q, D] in fp32."""
        q = self.q_in(q_feats.float()) + self.type_emb[0]
        kv = self.kv_in(kv_feats.float()) + self.type_emb[1]
        pad = (~kv_mask) if kv_mask is not None else None
        for blk in self.blocks:
            q = blk(q, kv, pad, None)
        return self.out(self.out_norm(q))

    def forward(self, q_feats: torch.Tensor, kv_feats: torch.Tensor, kv_mask: torch.Tensor | None = None) -> torch.Tensor:
        """q_feats + alpha * delta, in q_feats' dtype (batched [B, Q, D] or one page [Q, D] with kv [N, D])."""
        single = q_feats.dim() == 2
        if single:
            q_feats, kv_feats = q_feats[None], kv_feats[None]
            kv_mask = kv_mask[None] if kv_mask is not None else None
        d = self.delta(q_feats, kv_feats, kv_mask)
        out = q_feats + (self.alpha * d).to(q_feats.dtype)
        return out[0] if single else out

    def pages(self, q_list: list, kv_list: list) -> list:
        """One padded batch over several pages: q_list[i] [Q_i, D], kv_list[i] [N_i, D] -> list of [Q_i, D]."""
        dev, D = q_list[0].device, q_list[0].shape[-1]
        nq, nk = max(q.shape[0] for q in q_list), max(k.shape[0] for k in kv_list)
        Q = torch.zeros(len(q_list), nq, D, device=dev, dtype=q_list[0].dtype)
        KV = torch.zeros(len(kv_list), nk, D, device=dev, dtype=kv_list[0].dtype)
        M = torch.zeros(len(kv_list), nk, dtype=torch.bool, device=dev)
        for i, (q, k) in enumerate(zip(q_list, kv_list)):
            Q[i, :q.shape[0]] = q
            KV[i, :k.shape[0]] = k
            M[i, :k.shape[0]] = True
        out = self.forward(Q, KV, M)
        return [out[i, :q.shape[0]] for i, q in enumerate(q_list)]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def save(module: ThumbResidual, path, extra: dict | None = None):
    torch.save({"config": module.config, "state_dict": module.state_dict(), **(extra or {})}, path)


def load(path, device="cpu") -> ThumbResidual:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ThumbResidual(**ck["config"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


def file_sha256(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
