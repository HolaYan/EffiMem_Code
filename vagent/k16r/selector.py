"""learned-1: the query-time page selector (docs/compact-visual-memory-method.md §5.1).

Features (one forward of the frozen reader over the k16 prompt, no target): decoder outputs at depths 0.5 and 0.75,
i.e. 0-based blocks round(f * L) - 1 (17 and 26 for L = 36). For each retired page j: the mean of the hidden states
of its 16 image tokens, concatenated with the hidden state of the <|vision_end|> token right after them -> 2 x H per
layer, 4 x H = 16384 over both layers (stored fp16). Two scalars: the page's BM25 score divided by the deck maximum,
and its relative position j / max(n_ret - 1, 1).

Probe: LN -> Linear(d_in, 256) -> GELU -> Dropout(0.1) -> Linear(256, 1), plus a linear term of the two scalars;
one score per retired page. Loss: -log sum_{gold retired pages} softmax(scores), averaged over the batch.
Inference: top-1 retired page, ties to the earlier page.
"""
from __future__ import annotations

import torch
from torch import nn

DEPTHS = (0.5, 0.75)


def layer_ids(n_layers: int, depths=DEPTHS) -> list[int]:
    return [round(f * n_layers) - 1 for f in depths]


def page_features(hidden: dict, spans: list, retired: list, ids: torch.Tensor, vision_end_id: int) -> torch.Tensor:
    """[n_ret, 2 * H * len(layers)] fp16. hidden: {block: [L, H]}; spans: per page (start, end) of its image tokens;
    the <|vision_end|> token must follow each span."""
    rows = []
    for j in retired:
        s, e = spans[j]
        assert int(ids[e]) == vision_end_id, f"page {j}: token after the image is not <|vision_end|>"
        parts = []
        for b in sorted(hidden):
            h = hidden[b]
            parts += [h[s:e].float().mean(0), h[e].float()]
        rows.append(torch.cat(parts))
    return torch.stack(rows).half()


def scalars(bm25_norm: list[float], n_ret: int) -> torch.Tensor:
    return torch.tensor([[b, j / max(n_ret - 1, 1)] for j, b in enumerate(bm25_norm)], dtype=torch.float32)


class Probe(nn.Module):
    def __init__(self, d_in: int = 16384, hidden: int = 256, dropout: float = 0.1, n_scalars: int = 2):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, 1))
        self.lin = nn.Linear(n_scalars, 1)
        self.config = dict(d_in=d_in, hidden=hidden, dropout=dropout, n_scalars=n_scalars)

    def forward(self, feats: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        """feats [n_ret, d_in], sc [n_ret, 2] -> scores [n_ret]."""
        return (self.mlp(feats.float()) + self.lin(sc.float())).squeeze(-1)


def listwise_loss(scores: torch.Tensor, gold: list[int]) -> torch.Tensor:
    """-log sum over gold retired pages of softmax(scores)."""
    lp = torch.log_softmax(scores, -1)
    return -torch.logsumexp(lp[torch.tensor(gold, device=scores.device)], 0)


def top1(scores: torch.Tensor) -> int:
    """argmax, ties to the earliest page."""
    m = scores.max()
    return int((scores == m).nonzero()[0, 0])


def save(probe: Probe, path, extra: dict | None = None):
    torch.save({"config": probe.config, "state_dict": probe.state_dict(), **(extra or {})}, path)


def load(path, device="cpu") -> Probe:
    ck = torch.load(path, map_location=device, weights_only=False)
    p = Probe(**ck["config"])
    p.load_state_dict(ck["state_dict"])
    return p.to(device).eval()
