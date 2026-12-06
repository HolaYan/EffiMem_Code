"""hist_trace (2026-10-30): TRACE selection math and the policy end to end on the mock server."""
from __future__ import annotations

import json
import math

import pytest
import torch

from vagent.profiling.recorder import load_request
from vagent.trace.select import (_medoid_regions, alpha_star, current_keep, factor_k, greedy_order, history_keep,
                                 prior_field, relevance)


def test_relevance_softmax_of_zscored_max_cosine():
    z = torch.eye(4)
    U = torch.tensor([[1.0, 0, 0, 0]])
    a = relevance(z, U)
    assert torch.isclose(a.sum(), torch.tensor(1.0)) and int(a.argmax()) == 0
    assert torch.allclose(a[1:], a[1].expand(3))                       # equal cosines -> equal weights
    assert torch.allclose(relevance(z, None), torch.full((4,), 0.25))
    assert torch.allclose(relevance(torch.ones(3, 2) / math.sqrt(2), torch.tensor([[1.0, 0]])), torch.full((3,), 1 / 3))


def test_prior_field_max_over_overlaps_and_density():
    # 4 x 4 token grid over a 40 x 40 image; box A covers 4 tokens with E = 2 (rho .5), box B 1 token with E = 1 (rho 1)
    p = prior_field([[0, 0, 20, 20, 2.0], [0, 0, 10, 10, 1.0]], 40, 40, 4, 4)
    P = p.view(4, 4)
    assert torch.isclose(p.sum(), torch.tensor(1.0, dtype=p.dtype))
    assert P[0, 0] > P[0, 1] == P[1, 1] > 0 and float(P[2:, :].sum()) == 0 and float(P[:, 2:].sum()) == 0
    assert prior_field([], 40, 40, 4, 4) is None


def test_alpha_star_keeps_effective_count():
    p = torch.zeros(100, dtype=torch.float64)
    p[:5] = 0.2
    a = alpha_star(p, k=50, cap=6.0)
    m = 1 + a * 100 * p
    assert 0 < a < 6 and float(m.sum() ** 2 / (m * m).sum()) >= 50 - 1e-6
    assert alpha_star(torch.full((100,), 0.01, dtype=torch.float64), k=50, cap=2.0) == 2.0   # flat prior: cap


def test_greedy_order_novelty_and_relevance():
    z = torch.tensor([[1.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    a = torch.tensor([0.4, 0.4, 0.1, 0.1])
    pi = greedy_order(z, a, torch.ones(4), 3)
    assert pi[0] in (0, 1) and set(pi[1:]) == {2, 3}                   # the duplicate has zero residual
    pi_m = greedy_order(z, a, torch.tensor([1.0, 1.0, 1.0, 100.0]), 1)
    assert pi_m == [3]                                                 # a strong prior wins the first slot


def test_history_keep_prefix_plus_medoids():
    torch.manual_seed(0)
    z = torch.nn.functional.normalize(torch.randn(50, 512), dim=1)
    pi = list(range(49, -1, -1))
    keep = history_keep(pi, z, 10, 0.10)
    assert len(keep) == 10 and keep == sorted(keep)
    assert set(pi[:9]) <= set(keep)                                    # protected prefix k_h - ceil(.1 k_h) = 9
    assert history_keep(pi, z, 60, 0.1) == list(range(50))
    regions = _medoid_regions(torch.randn(23, 8), 5)
    sizes = [e - s for s, e in regions]
    assert sum(sizes) == 23 and set(sizes) <= {4, 5} and regions[0][0] == 0 and regions[-1][1] == 23
    assert all(regions[i][1] == regions[i + 1][0] for i in range(4))


def test_current_keep_prefix_plus_stride():
    pi = list(range(99, -1, -1))
    keep = current_keep(pi, 100, 50, 0.2)                              # g_c = 10, prefix 40 = tokens 60..99
    assert len(keep) == 50 and set(range(60, 100)) <= set(keep)
    stride = [k for k in keep if k < 60]
    assert stride == list(range(0, 60, 6))                             # stride ceil(60 / 10) = 6 over the complement
    assert current_keep(pi, 100, 100, 0.2) == list(range(100))
    keep = current_keep(list(range(966)), 966, 462, 0.2)              # 86 stride reps < g_c = 93: topped up from pi
    assert len(keep) == 462 == len(set(keep))


def test_factor_k():
    assert factor_k(100) == (10, 10) and factor_k(97) == (10, 9) and factor_k(4) == (2, 2)
    r, c = factor_k(1234)
    assert r * c <= 1234 and r >= c and 1234 - r * c < c + 1


pytest.importorskip("openhands.sdk")


def test_trace_e2e(mock_server, androtmem_data, tmp_path):
    from tests.conftest import base_cfg
    from tests.test_history_text_e2e import _checks
    from vagent.runner import run
    ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    cfg = {"c": 0.5, "h": 0.1, "features": "zeros", "layout": "stub"}
    r = run(base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="hist_trace", policy_cfg=cfg,
                     tool_mode="native", probe={"mode": "teacher"}, name="trace"))
    calls = _checks(r)
    assert mock_server.state.n_embeds > 0
    roles = {"cur": set(), "hist": set()}
    for cid in calls.call_id:
        msgs = load_request(r, cid)["request"]["messages"]
        flat = [p for m in msgs if isinstance(m.get("content"), list) for p in m["content"]]
        imgs = [p["image_url"]["url"] for p in flat if p.get("type") == "image_url"]
        assert not any(p.get("type") == "image_embeds" for p in flat)   # recorded requests keep the markers
        assert "/tracecur" in imgs[-1]                                  # the current frame is cropped at admission
        assert all("/tracehist" in u for u in imgs[:-1])               # every history frame at k_h
        for u in imgs:
            role = "cur" if "/tracecur" in u else "hist"
            roles[role].add(int(u.rsplit("/trace" + role, 1)[1].split("_", 1)[0]))
    # mock screens: 629 tokens -> k_c = 306 (18 x 17 <= 314), k_h = 63 (9 x 7)
    assert roles["cur"] == {306} and roles["hist"] == {63}
    assert (calls["prompt_tokens"] - calls["ledger_total"]).abs().max() <= 16
