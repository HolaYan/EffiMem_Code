"""hist_learned (vagent/memory/history_learned.py): the learned controller inside the InPlace shell.

Unit level, CPU only: a tiny predictor (constant or feature-indexed) and a hand-written cost profile are written to
tmp_path; the view fixtures are those of tests/test_history_text.py.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from tests.test_history_text import ImageContent, TextContent, _render, _setup  # noqa: F401
from tests.test_xml_text import TEXT_SCREEN
from vagent.controller.features import FEATURE_NAMES, N_FEATURES
from vagent.controller.predictor import Predictor, _mlp
from vagent.memory.history_images import PLACEHOLDER
from vagent.memory.history_learned import HistoryLearnedPolicy
from vagent.memory.protocol_policies import make_policy

IMG_TOK = 968   # a 1080x2400 screenshot under the default Qwen pixel caps


def _assets(tmp_path, bias: float = 0.1):
    """A predictor that outputs `bias` for every move (zero weights) and a cost profile; returns (pred dir, cost json)."""
    pdir = tmp_path / "pred"
    pdir.mkdir()
    m = _mlp(N_FEATURES, (8,))
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m[-1].bias.fill_(bias)
    torch.save(m.state_dict(), pdir / "single.pt")
    (pdir / "meta.json").write_text(json.dumps({"feature_names": FEATURE_NAMES, "feature_mean": [0.0] * N_FEATURES,
                                                 "feature_std": [1.0] * N_FEATURES, "hidden": [8],
                                                 "med_abs_d": {"androtmem": 0.05, "all": 0.05}}))
    cj = tmp_path / "cost.json"
    cj.write_text(json.dumps({"params": {"a": 0.0, "b": 1.0, "c": 0.0, "d": 0.5, "e": 0.5},
                              "out_tokens": {"androtmem": 40.0}}))
    return str(pdir), str(cj)


class _FakePred:
    """d = base - w * to_thumb_text (prefers the thumbnail rung when w > 0); no residual."""

    residual_model = None

    def __init__(self, base=0.1, w=0.0):
        self.base, self.w = base, w
        self.i_thumb = FEATURE_NAMES.index("to_thumb_text")

    def predict(self, rows):
        return np.array([self.base - self.w * r[self.i_thumb] for r in rows], dtype=np.float32)

    def residual(self, rows):
        return np.zeros(len(rows), dtype=np.float32)

    def typical_magnitude(self, bench):
        return 0.05


def _cfg(pdir, cj, **kw):
    base = {"budget": 1100, "old": "xml_text", "bench": "androtmem", "predictor": pdir, "cost_model": cj,
            "controller": "joint", "text_tokenizer": "approx", "low_water": 0.5}
    base.update(kw)
    return base


def _policy(tmp_path, env, pdir, cj, **kw):
    HistoryLearnedPolicy._shared.clear()
    return make_policy("hist_learned", env, _cfg(pdir, cj, **kw))


def _hist_cost(pol, out):
    """Tokens of the two history slots as rendered (image / thumbnail / text / placeholder)."""
    tot = 0
    for _i, k, v in out[:-1]:
        if k == "img" and "compact" in v:
            tot += pol._img_tokens(v[len("file://"):])
        elif k == "img":
            tot += IMG_TOK
        elif v == PLACEHOLDER:
            tot += pol._placeholder_tokens()
        elif v.startswith("["):
            tot += pol._count_text(v)
    return tot


def test_registered_and_validation(tmp_path):
    pdir, cj = _assets(tmp_path)
    env, _view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN])
    assert type(_policy(tmp_path, env, pdir, cj)) is HistoryLearnedPolicy
    for bad in ({"controller": "magic"}, {"bench": "nope"}, {"predictor": ""}, {"select": "recent"}, {"compact_frac": 1.0},
                {"old": "drop"}, {"min_text_chars": 50}):
        with pytest.raises(ValueError):
            _policy(tmp_path, env, pdir, cj, **bad)


def test_over_budget_every_controller_commits_a_feasible_plan(tmp_path):
    pdir, cj = _assets(tmp_path)
    for ctrl in ("joint", "serial_gate", "serial_ledger", "fixed_batch"):
        env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
        pol = _policy(tmp_path, env, pdir, cj, controller=ctrl, lam=0.0)
        out = _render(pol.filter_view(view))
        imgs = [u for _i, k, u in out if k == "img"]
        assert imgs[-1].endswith("shot2.png"), ctrl                     # the current observation is never touched
        hist = [x for x in out if x[0] < 2 and not x[2].startswith("Action recorded")]
        assert _hist_cost(pol, hist + [out[-1]]) <= 1100, (ctrl, hist)  # the plan fits the budget
        st = pol.store_state()
        if ctrl != "fixed_batch":
            assert st["n_decisions"] == 1 and st["n_rewrites"] == 1 and st["n_forced"] == 1 and st["n_noop"] == 0, (ctrl, st)
        assert st["controller"] == ctrl and st["budget_n"] == 1


def test_under_budget_lambda_zero_is_noop_and_large_lambda_compresses(tmp_path):
    pdir, cj = _assets(tmp_path, bias=0.1)   # every move predicted harmful (+0.1 nats/token)
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = _policy(tmp_path, env, pdir, cj, budget=5000, lam=0.0)
    out = _render(pol.filter_view(view))
    assert sum(1 for _i, k, u in out if k == "img" and "compact" not in u) == 3
    st = pol.store_state()
    assert st["n_noop"] == 1 and st["n_rewrites"] == 0 and st["n_forced"] == 0
    # a very large lambda: the K-read saving of a shorter prompt outweighs the predicted loss -> rewrite below budget
    env2, view2, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol2 = _policy(tmp_path, env2, pdir, cj, budget=5000, lam=1e6)
    out2 = _render(pol2.filter_view(view2))
    assert sum(1 for _i, k, u in out2 if k == "img" and "compact" not in u) < 3
    st2 = pol2.store_state()
    assert st2["n_rewrites"] == 1 and st2["n_forced"] == 0 and st2["last_decision"]["kind"] == "joint"
    assert st2["lambda"] == pytest.approx(1e6 * st2["lambda0"])


def test_serial_gate_and_ledger_under_budget(tmp_path):
    pdir, cj = _assets(tmp_path, bias=0.1)
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = _policy(tmp_path, env, pdir, cj, budget=5000, lam=0.0, controller="serial_gate")
    pol.filter_view(view)
    assert pol.store_state()["last_decision"]["kind"] == "gate_noop"
    env2, view2, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol2 = _policy(tmp_path, env2, pdir, cj, budget=5000, lam=1e6, controller="serial_ledger")
    pol2.filter_view(view2)
    st = pol2.store_state()
    assert st["last_decision"]["kind"] in ("ledger_commit", "ledger_wait") and st["n_decisions"] == 1
    if st["last_decision"]["kind"] == "ledger_commit":
        assert st["n_ledger_commits"] == 1 and st["n_rewrites"] == 1


def test_thumb_text_rung_renders_thumbnail_then_text_and_compact_zero_has_no_thumbnails(tmp_path):
    pdir, cj = _assets(tmp_path)
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = _policy(tmp_path, env, pdir, cj, budget=1600, lam=0.0)
    pol.pred = _FakePred(base=0.1, w=0.3)   # the thumbnail rung is predicted cheapest in loss
    out = _render(pol.filter_view(view))
    imgs = [u for _i, k, u in out if k == "img"]
    thumbs = [u for u in imgs if "compact25_" in u]
    assert thumbs, out
    i = out.index(next(x for x in out if x[1] == "img" and "compact25_" in x[2]))
    assert out[i + 1][1] == "text" and out[i + 1][2].startswith("[thumbnail above: earlier screen"), out[i: i + 2]
    st = pol.store_state()
    assert st["n_thumb_rungs"] >= 1 and st["compact_frac"] == 0.25
    ids = pol.expected_contents()
    assert any(s.endswith("@thumbtext") for s in ids) and any(s.endswith("@compact") for s in ids)
    assert not any(s.endswith("@xml") and s.replace("@xml", "@thumbtext") in ids for s in ids)   # the plain text rung is idle
    env2, view2, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol2 = _policy(tmp_path, env2, pdir, cj, budget=1100, lam=0.0, compact_frac=0.0)
    out2 = _render(pol2.filter_view(view2))
    assert not any("compact" in u for _i, k, u in out2 if k == "img")
    assert pol2.store_state()["n_thumb_rungs"] == 0


def test_fixed_batch_uses_the_learned_order(tmp_path):
    pdir, cj = _assets(tmp_path)
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = _policy(tmp_path, env, pdir, cj, budget=1500, controller="fixed_batch", compact_frac=0.0, low_water=1.0)
    i_pos = FEATURE_NAMES.index("rel_pos")

    class NewestCheap(_FakePred):   # the newest history slot is predicted harmless, the oldest harmful
        def predict(self, rows):
            return np.array([1.0 - r[i_pos] for r in rows], dtype=np.float32)
    pol.pred = NewestCheap()
    out = _render(pol.filter_view(view))
    # over budget by one image: the sweep evicts the lowest predicted loss first -> the NEWER history slot became text
    texts = [(i, t) for i, k, t in out if k == "text" and t.startswith("[earlier screen")]
    assert len(texts) == 1 and texts[0][0] == 1, out
    assert any(k == "img" and u.endswith("shot0.png") for _i, k, u in out)


def test_second_call_keeps_state_and_counts(tmp_path):
    pdir, cj = _assets(tmp_path)
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = _policy(tmp_path, env, pdir, cj, budget=1100, lam=0.0)
    pol.filter_view(view)
    out = _render(pol.filter_view(view))   # same view again: nothing new to admit, the plan stands
    st = pol.store_state()
    assert st["n_decisions"] == 2 and st["budget_n"] == 2
    assert _hist_cost(pol, [x for x in out if x[0] < 2 and not x[2].startswith("Action recorded")] + [out[-1]]) <= 1100


# ---- v11 baselines (2026-10-29): the same shell with another mechanism ------------------------------------------------
def _hcfg(cj, **kw):
    base = {"budget": 1100, "old": "xml_text", "bench": "androtmem", "predictor": "", "cost_model": cj,
            "text_tokenizer": "approx", "low_water": 0.5, "compact_frac": 0.0}
    base.update(kw)
    return base


def test_heuristic_fixed_batch_is_inplace_h(tmp_path):
    """CADOC/TRACE-style controls run without a predictor; heuristic + fixed_batch reproduces hist_text exactly."""
    _pdir, cj = _assets(tmp_path)
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    HistoryLearnedPolicy._shared.clear()
    pol = make_policy("hist_learned", env, _hcfg(cj, controller="fixed_batch", scorer="heuristic"))
    out = _render(pol.filter_view(view))
    env2, view2, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    ref = make_policy("hist_text", env2, {"budget": 1100, "old": "xml_text", "select": "value", "rewrite": "batched",
                                           "low_water": 0.5, "text_in_budget": True, "text_tokenizer": "approx"})
    out2 = _render(ref.filter_view(view2))
    norm = lambda o: [(i, k, v.split("/")[-1] if k == "img" else v) for i, k, v in o]
    assert norm(out) == norm(out2)
    st = pol.store_state()
    assert st["has_predictor"] is False and st["scorer"] == "heuristic" and st["typical_d"] == 0.01
    with pytest.raises(ValueError):   # the signed scorer needs the predictor
        make_policy("hist_learned", env, _hcfg(cj, scorer="signed"))


def test_heuristic_ledger_proposes_the_sweep_under_budget(tmp_path):
    """CADOC-adapt: under budget but above low water the proposal is InPlace-H's sweep; the ledger times its commit."""
    _pdir, cj = _assets(tmp_path)
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    HistoryLearnedPolicy._shared.clear()
    pol = make_policy("hist_learned", env, _hcfg(cj, controller="serial_ledger", scorer="heuristic", budget=2500, lam=1e-9))
    out = _render(pol.filter_view(view))
    st = pol.store_state()
    ld = st["last_decision"]
    assert ld["kind"] in ("ledger_commit", "ledger_wait") and ld["forced"] is False and st["n_decisions"] == 1
    if ld["kind"] == "ledger_wait":
        assert sum(1 for _i, k, _u in out if k == "img") == 3 and st["n_rewrites"] == 0
    else:
        assert st["n_rewrites"] == 1 and st["n_ledger_commits"] == 1
    # far below low water: nothing to propose
    env2, view2, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN])
    pol2 = make_policy("hist_learned", env2, _hcfg(cj, controller="serial_ledger", scorer="heuristic", budget=9000))
    pol2.filter_view(view2)
    assert pol2.store_state()["last_decision"]["kind"] == "noop_no_proposal"


def test_native_only_renders_thumbnails_not_text(tmp_path):
    """TRACE-adapt: the image-only carrier - below the image only the thumbnail, then the placeholder."""
    _pdir, cj = _assets(tmp_path)
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    HistoryLearnedPolicy._shared.clear()
    with pytest.raises(ValueError):
        make_policy("hist_learned", env, _hcfg(cj, controller="fixed_batch", scorer="relevance", native_only=True))
    pol = make_policy("hist_learned", env, _hcfg(cj, controller="fixed_batch", scorer="relevance", native_only=True,
                                                   compact_frac=0.25, budget=1300))
    out = _render(pol.filter_view(view))
    hist = [x for x in out[:-1] if not x[2].startswith("Action recorded")]
    assert hist, out
    for _i, k, v in hist:
        assert (k == "img" and ("compact" in v or v.endswith(".png"))) or v == PLACEHOLDER, (k, v)
    assert any(k == "img" and "compact" in v for _i, k, v in hist)        # at least one slot is a thumbnail
    assert not any(k == "text" and v.startswith("[") for _i, k, v in hist)  # never the text rung
    assert pol.store_state()["native_only"] is True and pol.store_state()["n_thumb_rungs"] == 0  # fixed_batch path


def test_compact_pool_renders_markers_and_sends_embeds(tmp_path):
    """compact: pool (v12) - the compact rung is the pool2 marker (a quarter of the tokens), and at the egress the
    markers and the request's other images become image_embeds (zero features here)."""
    from vagent.vision.features import pooled_grid
    pdir, cj = _assets(tmp_path)
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    for bad in ({"compact": "magic"}, {"compact": "pool", "compact_frac": 0.3, "features": "zeros"}, {"compact": "pool"}):
        with pytest.raises(ValueError):
            _policy(tmp_path, env, pdir, cj, **bad)
    pol = _policy(tmp_path, env, pdir, cj, budget=1600, lam=0.0, compact="pool", features="zeros")
    pol.pred = _FakePred(base=0.1, w=0.3)
    out = _render(pol.filter_view(view))
    markers = [u for _i, k, u in out if k == "img" and "compact25_pool2_" in u]
    assert markers, out
    mpath = markers[0][len("file://"):]
    g = pooled_grid(1080, 2400, 2)
    k = g[1] * g[2] // 4
    assert pol._img_tokens(mpath) == k + 2 and k < IMG_TOK // 3   # the marker counts k (+ vision start / end)
    i = out.index(next(x for x in out if x[1] == "img" and "compact25_pool2_" in x[2]))
    assert out[i + 1][1] == "text" and out[i + 1][2].startswith("[thumbnail above: earlier screen")
    # egress: the recorded prompt holds the marker and the current screen as file urls -> all image_embeds
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": markers[0]}},
                                         {"type": "text", "text": out[i + 1][2]},
                                         {"type": "image_url", "image_url": {"url": out[-1][2]}}]}]
    req, n = pol.transform_request({"messages": msgs})
    parts = req["messages"][0]["content"]
    assert n == 2 and [p["type"] for p in parts] == ["image_embeds", "text", "image_embeds"]
    from vagent.trace.transport import embeds_tokens
    assert embeds_tokens(parts[0]) == k and embeds_tokens(parts[2]) == IMG_TOK - 2
    st = pol.store_state()
    assert st["compact"] == "pool" and st["pool_scale"] == 2 and st["n_embeds_sent"] == 1 and st["n_full_embeds_sent"] == 1
    assert st["n_thumb_rungs"] >= 1 and st["n_markers"] >= 1
    ids = pol.expected_contents()
    assert any(s.endswith("@compact") for s in ids)
    # a request without markers is left alone (and so is every request in thumb mode)
    req2, n2 = pol.transform_request({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": out[-1][2]}}]}]})
    assert n2 == 0 and req2["messages"][0]["content"][0]["type"] == "image_url"
    env3, view3, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN])
    pol3 = _policy(tmp_path, env3, pdir, cj)
    assert pol3.transform_request({"messages": msgs}) == ({"messages": msgs}, 0)


class _Ctx:
    def __init__(self, last_agent):
        self.last_agent = last_agent


def _recorded_prompt(tmp_path, n_imgs: int) -> list[dict]:
    """What the proxy recorded for the previous agent call: images shot0..shot{n-1} as file urls, the last = current."""
    from pathlib import Path
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "task"}]}]
    for k in range(n_imgs):
        msgs.append({"role": "user", "content": [{"type": "text", "text": f"Action recorded for step {k}."},
                                                 {"type": "image_url", "image_url": {"url": Path(tmp_path / f"shot{k}.png").resolve().as_uri(), "detail": "auto"}}]})
    return msgs


def test_rehearse_rewrites_the_recorded_prompt_and_gates_on_the_measured_loss(tmp_path):
    """Self-GC-adapt: the proposal is scored on the last reply (prompt as seen vs rewritten); commit iff the measured
    loss plus the serving cost of the new prompt is below the serving cost of leaving it."""
    _pdir, cj = _assets(tmp_path)
    reply = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "act", "arguments": "{}"}}]}
    for delta, expect in ((0.0, "rehearse_commit"), (10.0, "rehearse_reject")):
        env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
        HistoryLearnedPolicy._shared.clear()
        with pytest.raises(ValueError):
            make_policy("hist_learned", env, _hcfg(cj, controller="joint", scorer="relevance", rehearse=True))
        pol = make_policy("hist_learned", env, _hcfg(cj, controller="serial_gate", scorer="relevance", rehearse=True,
                                                       budget=5000, lam=1.0))   # lam 1: the serving term is ~typical_d per 1K tokens
        assert pol.needs_aux_llm and pol.aux_usage == "rehearse"
        pol.set_aux_llm("http://x/ep/e/rehearse/v1", "m")
        pol.episode_ctx = _Ctx({"messages": _recorded_prompt(tmp_path, 2), "tools": [], "reply": reply, "step": 1})
        seen = []

        def fake_nll(messages, tools, rep, _d=delta):
            seen.append(messages)
            n_rewritten = sum(1 for m in messages for p in (m["content"] if isinstance(m["content"], list) else [])
                              if p.get("type") == "text" and (p["text"] == PLACEHOLDER or p["text"].startswith("[")))
            return {"ok": True, "nll_per_tok": 1.0 + _d * n_rewritten, "prompt_tokens": 100}
        pol._nll = fake_nll
        out = _render(pol.filter_view(view))
        st = pol.store_state()
        ld = st["last_decision"]
        assert ld["kind"] == expect, (delta, ld)
        assert st["n_rehearsals"] == 1 and st["n_rehearsal_fail"] == 0 and st["rehearse_prompt_tokens"] == 200
        assert len(seen) == 2 and seen[0] == _recorded_prompt(tmp_path, 2)          # the prompt as the agent saw it
        base, prop = seen[0], seen[1]
        assert prop[:2] == base[:2] and prop[3] == base[3]                           # the then-current image is not rewritten
        changed = prop[2]["content"]
        assert changed[0] == base[2]["content"][0] and changed[1]["type"] == "text"  # shot0's image part -> its rung
        assert ld["n_measured"] == 1
        n_img = sum(1 for _i, k, _u in out if k == "img" and "compact" not in _u)
        assert (n_img == 3) if expect == "rehearse_reject" else (n_img < 3), (expect, out)
        if expect == "rehearse_reject":
            assert st["n_rehearsal_reject"] == 1 and st["n_rewrites"] == 0
    # nothing recorded yet (first call): the gate falls back to the prediction
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    HistoryLearnedPolicy._shared.clear()
    pol = make_policy("hist_learned", env, _hcfg(cj, controller="serial_gate", scorer="relevance", rehearse=True, budget=5000, lam=1e6))
    pol.filter_view(view)
    ld = pol.store_state()["last_decision"]
    assert ld["kind"] in ("gate_commit", "gate_noop") and ld.get("rehearsed") is False
