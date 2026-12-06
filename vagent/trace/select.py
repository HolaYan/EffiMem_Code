"""TRACE token selection (arXiv:2609.10297; re-implemented 2026-10-30, the authors' code is not released).

For one screenshot with N decoder-facing visual tokens z_j (Qwen3-VL merger outputs, which live in the decoder's input
space; unit-normalised) and the task instruction:

  relevance  a_j = softmax_j( zscore_j( max_{u in U} cos(z_j, u) ) / tau )            (Eq. 2; tau = 1)
             U = the instruction's token embeddings (decoder input table), unit-normalised, their normalised mean
             prepended; zero variance -> uniform a
  prior      boxes (OmniParser, energy E_b) scattered onto the token grid: a token covered by box b gets rho_b = E_b / n_b
             (n_b tokens covered), overlaps take the max -> field P, p = P / ||P||_1; m_j = 1 + alpha N p_j      (Sec. 3.2)
             alpha = min(alpha_cap, alpha*), alpha* = max{0 <= alpha <= cap: (sum m)^2 / sum m^2 >= zeta k}        (Eq. 9)
             no detection -> no prior (m = 1)
  order pi   greedy matching pursuit: j* = argmax_{j not in S} log a_j + log d_j^2(S),
             d_j^2(S) = m_j ||z_j - Proj_span(z_S) z_j||^2                                                  (Eq. 3, 5)
  history    k_h tokens: the protected prefix pi[:k_h - g_h] plus g_h medoids, g_h = ceil(rho_hist k_h); medoids of
             contiguous regions of the raster-ordered complement (sizes floor / ceil of |L| / g_h, chosen by a DP that
             minimises the largest within-region sum of squared distances), on 256-channel stride slices of z_j,
             renormalised                                                                                (Eq. 6, Alg. 2)
"""
from __future__ import annotations

import math

import torch


def prior_field(boxes: list, w: int, h: int, gh: int, gw: int) -> torch.Tensor | None:
    """p over the gh x gw token grid (raster order), or None without detections. Boxes in image pixels."""
    if not boxes:
        return None
    P = torch.zeros(gh, gw, dtype=torch.float64)
    for x1, y1, x2, y2, e in boxes:
        c0, c1 = int(math.floor(x1 * gw / w)), int(math.ceil(x2 * gw / w))
        r0, r1 = int(math.floor(y1 * gh / h)), int(math.ceil(y2 * gh / h))
        c0, r0 = max(0, min(gw - 1, c0)), max(0, min(gh - 1, r0))
        c1, r1 = max(c0 + 1, min(gw, c1)), max(r0 + 1, min(gh, r1))
        n = (r1 - r0) * (c1 - c0)
        rho = float(e) / n
        P[r0:r1, c0:c1] = torch.clamp(P[r0:r1, c0:c1], min=rho)
    s = float(P.sum())
    if s <= 0:
        return None
    return (P / s).flatten()


def alpha_star(p: torch.Tensor, k: int, cap: float, zeta: float = 1.0) -> float:
    """Largest alpha in [0, cap] whose prior weights keep an effective count (sum m)^2 / sum m^2 >= zeta k."""
    N = p.numel()

    def ess(a: float) -> float:
        m = 1.0 + a * N * p
        return float(m.sum() ** 2 / (m * m).sum())

    if ess(cap) >= zeta * k:
        return float(cap)
    lo, hi = 0.0, float(cap)
    for _ in range(50):
        mid = (lo + hi) / 2
        if ess(mid) >= zeta * k:
            lo = mid
        else:
            hi = mid
    return lo


def relevance(z: torch.Tensor, U: torch.Tensor | None, tau: float = 1.0) -> torch.Tensor:
    """z [N, d] and U [T, d] unit-normalised -> a [N] (sums to 1)."""
    N = z.shape[0]
    if U is None or U.shape[0] == 0:
        return torch.full((N,), 1.0 / N, dtype=z.dtype, device=z.device)
    s = (z @ U.T).max(dim=1).values
    sd = s.std(unbiased=False)
    if float(sd) == 0.0:
        return torch.full((N,), 1.0 / N, dtype=z.dtype, device=z.device)
    return torch.softmax((s - s.mean()) / sd / tau, dim=0)


def greedy_order(z: torch.Tensor, a: torch.Tensor, m: torch.Tensor, k: int) -> list[int]:
    """Greedy matching pursuit (Gram-Schmidt on the residuals): the first k entries of pi."""
    N = z.shape[0]
    k = min(int(k), N)
    R = z.clone().float()
    la = torch.log(a.float().clamp_min(1e-30))
    lm = torch.log(m.float())
    taken = torch.zeros(N, dtype=torch.bool, device=z.device)
    out = []
    for _ in range(k):
        r2 = (R * R).sum(dim=1)
        score = la + lm + torch.log(r2.clamp_min(1e-30))
        score[taken] = -float("inf")
        j = int(score.argmax())
        out.append(j)
        taken[j] = True
        q = R[j] / r2[j].sqrt().clamp_min(1e-12)
        R -= (R @ q).unsqueeze(1) * q.unsqueeze(0)
    return out


def _medoid_regions(h: torch.Tensor, g: int) -> list[tuple[int, int]]:
    """Contiguous regions of the rows of h (raster order), g of them, sizes floor / ceil of n / g, minimising the
    largest within-region sum of squared distances to the region mean (DP over which regions get the larger size)."""
    n = h.shape[0]
    lo = n // g
    n_hi = n - lo * g
    S1 = torch.cat([torch.zeros(1, h.shape[1], dtype=torch.float64), h.double().cumsum(0)])
    S2 = torch.cat([torch.zeros(1, dtype=torch.float64), (h.double() ** 2).sum(1).cumsum(0)])

    def sse(i: int, j: int) -> float:
        c = j - i
        v = S1[j] - S1[i]
        return float(S2[j] - S2[i] - (v @ v) / c)

    INF = float("inf")
    # dp[b][c]: best max-SSE after b regions of which c are large; position = b * lo + c
    dp = [[INF] * (n_hi + 1) for _ in range(g + 1)]
    back = [[None] * (n_hi + 1) for _ in range(g + 1)]
    dp[0][0] = 0.0
    for b in range(g):
        for c in range(min(b, n_hi) + 1):
            if dp[b][c] == INF:
                continue
            pos = b * lo + c
            for big in (0, 1):
                c2 = c + big
                if c2 > n_hi or (lo + big) == 0:
                    continue
                val = max(dp[b][c], sse(pos, pos + lo + big))
                if val < dp[b + 1][c2]:
                    dp[b + 1][c2] = val
                    back[b + 1][c2] = c
    regions, c = [], n_hi
    for b in range(g, 0, -1):
        cp = back[b][c]
        start = (b - 1) * lo + cp
        end = b * lo + c
        regions.append((start, end))
        c = cp
    return regions[::-1]


def history_keep(pi: list[int], z: torch.Tensor, k_h: int, rho_hist: float) -> list[int]:
    """Token indices a history frame keeps at k_h (prefix of pi + medoid coverage), raster order."""
    N = z.shape[0]
    k_h = min(int(k_h), N)
    if k_h >= N:
        return list(range(N))
    g = max(0, math.ceil(rho_hist * k_h))
    prefix = pi[:k_h - g]
    rest = sorted(set(range(N)) - set(prefix))
    g = min(g, len(rest))
    keep = list(prefix)
    if g > 0:
        d = z.shape[1]
        stride = max(1, d // 256)
        hs = z[rest][:, ::stride].double()
        hs = hs / hs.norm(dim=1, keepdim=True).clamp_min(1e-12)
        for s, e in _medoid_regions(hs, g):
            block = hs[s:e]
            mu = block.mean(0)
            keep.append(rest[s + int(((block - mu) ** 2).sum(1).argmin())])
    return sorted(keep)


def current_keep(pi: list[int], N: int, k_c: int, rho_cur: float) -> list[int]:
    """Token indices the CURRENT frame keeps at k_c: the protected prefix pi[:k_c - g_c] plus g_c stride
    representatives of its raster-ordered complement (stride ceil(|U_c| / g_c)), g_c = ceil(rho_cur k_c). Raster order."""
    k_c = min(int(k_c), N)
    if k_c >= N:
        return list(range(N))
    g = max(0, math.ceil(rho_cur * k_c))
    prefix = pi[:k_c - g]
    rest = sorted(set(range(N)) - set(prefix))
    g = min(g, len(rest))
    keep = list(prefix)
    if g > 0:
        stride = math.ceil(len(rest) / g)
        keep += rest[::stride][:g]
    if len(keep) < k_c:   # a ceil stride can yield fewer than g_c representatives: keep length k_c from pi's order
        have = set(keep)
        keep += [j for j in pi[k_c - g:] if j not in have][:k_c - len(keep)]
    return sorted(keep)


def factor_k(k: int) -> tuple[int, int]:
    """Largest near-square rows x cols <= k (rows >= cols): the compact grid the kept rows are sent on."""
    cols = max(1, math.isqrt(int(k)))
    return int(k) // cols, cols
