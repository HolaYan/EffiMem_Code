"""Signed-loss predictor d_psi and interaction residual J_omega (v11, 2026-10-29; paper §3.4).

Labels come from vagent.labels.generate (labels.jsonl next to the reference run): for a sampled call t under a
sampled compression state S_t, the per-reply-token NLL of the recorded reference output with slot i moved to r,
minus the NLL under S_t itself (rep "ref"). The trainer turns rows into one label per (call, slot, move):

    d = w_cur * delta_t + (1 - w_cur) * mean_{t' > t} delta_t'            (w_cur = 0.5 when later rows exist, else 1)

where t' are the later sampled calls of the same episode at which the same (slot, move) was scored - the "later
reference decisions" of eq. losslabel, each under its own sampled state (an approximation of holding S_t fixed,
recorded here). Rows failing the tail check are dropped. Features: vagent.controller.features (planning-time only).

Model: a small MLP (standardised features -> 128 -> 64 -> 1, SiLU, Huber loss) trained with Adam; episodes are
split 80/20 by hash into train / validation per benchmark, and the validation report (Spearman rank correlation,
sign agreement, MAE, and the same for a recency-only ranking) is written next to the weights. The residual
J_omega is a second MLP on the plan-shape features of the "multi" rows, trained to predict
delta_multi - sum of the single predictions (it is zero when the plan has one change).

    python -m vagent.controller.predictor train --labels runs/v8_labels_mmlb runs/v8_labels_xldocbench ... \
        --out runs/controller/pred_qwen3vl8b [--epochs 80] [--future-weight 0.5]
Live use: Predictor.load(dir).predict(rows) with rows = feature lists; .residual(...) for multi-slot plans.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from vagent.controller.features import (FEATURE_NAMES, N_FEATURES, N_RESIDUAL_FEATURES, MoveContext, bench_name,
                                        features, overlap, residual_features, slot_infos, words)

PHASH_THR = 4


def _mlp(n_in: int, hidden=(128, 64)):
    import torch.nn as nn
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


class Predictor:
    """Loaded weights + standardisation; CPU inference with a single torch thread (many episodes run concurrently)."""

    def __init__(self, single, residual, meta: dict):
        import torch
        torch.set_num_threads(1)
        self.single, self.residual_model, self.meta = single, residual, meta
        self.mu = np.array(meta["feature_mean"], dtype=np.float32)
        self.sd = np.array(meta["feature_std"], dtype=np.float32)
        self.rmu = np.array(meta.get("residual_mean") or [0.0] * N_RESIDUAL_FEATURES, dtype=np.float32)
        self.rsd = np.array(meta.get("residual_std") or [1.0] * N_RESIDUAL_FEATURES, dtype=np.float32)
        self.med_abs_d = {k: float(v) for k, v in (meta.get("med_abs_d") or {}).items()}

    @classmethod
    def load(cls, path: str | Path) -> "Predictor":
        import torch
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        single = _mlp(N_FEATURES, tuple(meta.get("hidden", (128, 64))))
        single.load_state_dict(torch.load(path / "single.pt", map_location="cpu"))
        single.eval()
        residual = None
        if (path / "residual.pt").exists():
            residual = _mlp(N_RESIDUAL_FEATURES, tuple(meta.get("residual_hidden", (32,))))
            residual.load_state_dict(torch.load(path / "residual.pt", map_location="cpu"))
            residual.eval()
        return cls(single, residual, meta)

    def predict(self, rows: list[list[float]]) -> np.ndarray:
        import torch
        if not rows:
            return np.zeros(0, dtype=np.float32)
        x = (np.asarray(rows, dtype=np.float32) - self.mu) / self.sd
        with torch.no_grad():
            return self.single(torch.from_numpy(x)).squeeze(-1).numpy()

    def residual(self, rows: list[list[float]]) -> np.ndarray:
        import torch
        if not rows or self.residual_model is None:
            return np.zeros(len(rows), dtype=np.float32)
        x = (np.asarray(rows, dtype=np.float32) - self.rmu) / self.rsd
        with torch.no_grad():
            return self.residual_model(torch.from_numpy(x)).squeeze(-1).numpy()

    def typical_magnitude(self, bench: str) -> float:
        b = bench_name(bench)
        if b in self.med_abs_d:
            return self.med_abs_d[b]
        return self.med_abs_d.get("all", 0.05)


# ---------------------------------------------------------------------------------------------------------------
# training data
# ---------------------------------------------------------------------------------------------------------------
def _phash_dup(a: str, b: str, cache: dict) -> bool:
    key = (a, b)
    if key not in cache:
        try:
            from PIL import Image

            from vagent.core.vision import perceptual_hash
            with Image.open(a) as ia, Image.open(b) as ib:
                cache[key] = (perceptual_hash(ia) - perceptual_hash(ib)) <= PHASH_THR
        except Exception:
            cache[key] = False
    return cache[key]


def _last_assistant_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "assistant":
            c = m.get("content")
            t = c if isinstance(c, str) else " ".join(p.get("text", "") for p in (c or []) if isinstance(p, dict))
            for tc in (m.get("tool_calls") or []):
                t += " " + str((tc.get("function") or {}).get("arguments") or "")
            return t
    return ""


def _slots_of_call(call, rows_of_call: list[dict], dup_cache: dict, is_doc: bool, task_words: set = frozenset()) -> list[dict]:
    """Slot dicts (features.slot_infos input) for every history slot of the call; token counts come from the label
    rows (img_tokens / text_tokens are recorded per sampled slot) and are 0 for unsampled slots' text."""
    tok = {}
    for r in rows_of_call:
        if r.get("slot_index") is not None and r["rep"] not in ("ref", "multi"):
            tok[r["slot_index"]] = (r.get("img_tokens") or 0, r.get("text_tokens") or 0)
    out = []
    last_words = words(_last_assistant_text(call.request.get("messages") or []))
    for i, s in enumerate(call.slots):
        src = s.source or {}
        page = (src.get("doc_id"), src.get("page")) if (is_doc and src.get("page") is not None) else None
        it, tt = tok.get(i, (0, 0))
        cov, jac = overlap(words(s.text), set(task_words), last_words)
        dup = False
        if not is_doc and i + 1 < len(call.slots):
            a, b = s.url, call.slots[i + 1].url
            a = a[len("file://"):] if a.startswith("file://") else a
            b = b[len("file://"):] if b.startswith("file://") else b
            dup = _phash_dup(a, b, dup_cache)
        out.append({"group": s.group, "is_doc": is_doc, "is_crop": bool(is_doc and src.get("crop") is not None),
                    "page": page, "img_tokens": it, "text_tokens": tt, "near_dup_next": dup, "cov_task": cov, "jacc_last": jac})
    return out


def build_examples(label_dir: Path, future_weight: float = 0.5) -> tuple[list[dict], list[dict]]:
    """(single examples, multi examples) of one label directory. Single: {x, y, bench, episode, ...};
    multi: {changes: [(x_single, cost_from, cost_to, slot_index)], y: delta_multi, n_slots, n_groups, ...}."""
    from vagent.labels.reference import ReferenceRun
    meta = json.loads((label_dir / "meta.json").read_text())
    ref = ReferenceRun(meta["run"], xml_max_chars=meta.get("xml_max_chars", 1000), min_text_chars=meta.get("min_text_chars", 120))
    bench = bench_name(ref.dataset_cfg["name"])
    is_doc = ref.kind == "doc"
    rows_by_ep: dict[str, list[dict]] = defaultdict(list)
    for line in open(label_dir / "labels.jsonl"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok") and r.get("tail_ok", True) and r.get("nll_per_tok") is not None:
            rows_by_ep[r["episode_id"]].append(r)
    episodes = {e["episode_id"]: e for e in ref.episodes()}
    singles, multis = [], []
    noise: list[float] = []
    emb_offset: list[float] = []   # nll(ref_emb) - nll(ref): the embeds-path offset a mixed label would carry
    dup_cache: dict = {}
    for eid, rows in rows_by_ep.items():
        ep = episodes.get(eid)
        if ep is None:
            continue
        calls = {c.call_id: c for c in ref.calls(ep, render=True)}   # rendered: the slots' source texts (overlap features)
        task_words = words(ref.task_text_of.get(eid, ""))
        by_call: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_call[r["call_id"]].append(r)
        # reference NLL per (call, state); ref2 (v11) = the same forward again -> noise floor; ref_emb (v12, compact
        # pool) = the reference state through the image_embeds path, the baseline of the rows that went that way
        ref_nll, ref2_nll, refemb_nll, ref_pooled = {}, {}, {}, {}
        for cid, rs in by_call.items():
            for r in rs:
                k = (cid, json.dumps(r["state"]))
                if r["rep"] == "ref":
                    ref_nll[k] = r["nll_per_tok"]
                    ref_pooled[k] = int(r.get("n_pooled_parts") or 0) > 0
                elif r["rep"] == "ref2":
                    ref2_nll[k] = r["nll_per_tok"]
                elif r["rep"] == "ref_emb":
                    refemb_nll[k] = r["nll_per_tok"]
        for k, v in ref2_nll.items():
            if k in ref_nll:
                noise.append(abs(v - ref_nll[k]))
        for k, v in refemb_nll.items():
            if k in ref_nll:
                emb_offset.append(v - ref_nll[k])

        def baseline(cid: str, r: dict) -> float | None:
            k = (cid, json.dumps(r["state"]))
            if int(r.get("n_pooled_parts") or 0) > 0 and not ref_pooled.get(k, False):
                return refemb_nll.get(k)   # the row went out as embeds, the reference did not: compare like with like
            return ref_nll.get(k)
        # per (slot_url, rep): deltas by call index, for the future term
        delta_by_move: dict[tuple, dict[int, float]] = defaultdict(dict)
        for cid, rs in by_call.items():
            for r in rs:
                if r["rep"] in ("ref", "ref2", "ref_emb", "multi"):
                    continue
                base = baseline(cid, r)
                if base is None:
                    continue
                delta_by_move[(r["slot_url"], r["rep"])][r["call_index"]] = r["nll_per_tok"] - base
        for cid, rs in by_call.items():
            call = calls.get(cid)
            if call is None or not call.slots:
                continue
            slots = _slots_of_call(call, rs, dup_cache, is_doc, task_words)
            infos = slot_infos(slots)
            cur_pages = {(d.get("doc_id"), d.get("page")) for d in (call.current or []) if d.get("page") is not None}
            for r in rs:
                if r["rep"] in ("ref", "ref2", "ref_emb"):
                    continue
                state = r["state"]
                base = baseline(cid, r)
                if base is None:
                    continue
                n_comp = sum(1 for s in state if s in ("thumb_text", "text", "placeholder"))
                frac_comp = n_comp / max(len(state), 1)
                top_img = r["state_kind"] == "ref"
                ctx = MoveContext(bench=bench, n_slots=len(call.slots), n_groups=call.n_groups,
                                  prompt_tokens=float(r.get("ref_prompt_tokens") or call.prompt_tokens or 0), current_pages=cur_pages)
                if r["rep"] == "multi":
                    chg = []
                    for ch in r["changes"]:
                        i = ch["slot_index"]
                        if i >= len(infos):
                            continue
                        rep_from, rep_to = state[i], ch["to"]
                        it, tt = slots[i]["img_tokens"], slots[i]["text_tokens"]
                        cf, ct = _rep_cost(rep_from, it, tt), _rep_cost(rep_to, it, tt)
                        x = features(ctx, infos[i], rep_from, rep_to, cf, ct, frac_comp, top_img)
                        chg.append((x, cf, ct, i))
                    if len(chg) >= 2:
                        multis.append({"changes": chg, "y": r["nll_per_tok"] - base, "n_slots": len(call.slots),
                                       "n_groups": call.n_groups, "bench": bench, "episode": eid})
                    continue
                i = r.get("slot_index")
                if i is None or i >= len(infos):
                    continue
                cur_delta = r["nll_per_tok"] - base
                fut = [d for ci, d in delta_by_move[(r["slot_url"], r["rep"])].items() if ci > r["call_index"]]
                y = cur_delta if not fut else (1 - future_weight) * cur_delta + future_weight * float(np.mean(fut))
                x = features(ctx, infos[i], r.get("rep_from") or state[i], r["rep"], r.get("cost_from") or 0,
                             r.get("cost_to") or 0, frac_comp, top_img)
                singles.append({"x": x, "y": y, "y_cur": cur_delta, "n_future": len(fut), "bench": bench, "episode": eid,
                                "group": infos[i].group, "n_groups": call.n_groups, "rep_to": r["rep"]})
    if noise:
        for e in singles:
            e["noise_med"] = float(np.median(noise))
    if emb_offset:
        for e in singles:
            e["emb_offset_med"] = float(np.median(emb_offset))
            e["emb_offset_mad"] = float(np.median(np.abs(np.asarray(emb_offset) - np.median(emb_offset))))
    return singles, multis


def _rep_cost(rep: str, img_tokens: int, text_tokens: int, placeholder_tokens: int = 8, thumb_frac: float = 0.25) -> float:
    """Approximate native cost of a rendering from the recorded token counts (the generator records exact
    cost_from / cost_to only for single-slot rows; multi rows use this)."""
    if rep == "img":
        return img_tokens
    if rep == "img_text":
        return img_tokens + text_tokens
    if rep == "thumb_text":
        return thumb_frac * img_tokens + text_tokens
    if rep == "text":
        return text_tokens if text_tokens else placeholder_tokens
    return placeholder_tokens


# ---------------------------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------------------------
def _split(ex: list[dict], val_frac: float) -> tuple[list[dict], list[dict]]:
    tr, va = [], []
    for e in ex:
        h = int(hashlib.sha1(e["episode"].encode()).hexdigest()[:8], 16) / 2 ** 32
        (va if h < val_frac else tr).append(e)
    return tr, va


def _fit_mlp(X: np.ndarray, y: np.ndarray, Xv: np.ndarray | None, yv: np.ndarray | None, hidden, epochs: int,
             lr: float, seed: int, log) -> tuple:
    import torch
    torch.manual_seed(seed)
    model = _mlp(X.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = torch.nn.HuberLoss(delta=0.5)
    Xt, yt = torch.from_numpy(X.astype(np.float32)), torch.from_numpy(y.astype(np.float32))
    best, best_state, bad = math.inf, None, 0
    n = len(Xt)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for k in range(0, n, 512):
            idx = perm[k:k + 512]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]).squeeze(-1), yt[idx])
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        model.eval()
        if Xv is not None and len(Xv):
            with torch.no_grad():
                pv = model(torch.from_numpy(Xv.astype(np.float32))).squeeze(-1).numpy()
            vl = float(np.mean(np.abs(pv - yv)))
        else:
            vl = tot / n
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"  epoch {ep:3d} train {tot / n:.4f} val_mae {vl:.4f}")
        if bad >= 15:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    if len(a) < 3:
        return float("nan")
    return float(spearmanr(a, b).correlation)


def _auc(score: np.ndarray, pos: np.ndarray) -> float | None:
    from scipy.stats import rankdata
    n1 = int(pos.sum()); n0 = len(pos) - n1
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(score)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _report(ex: list[dict], pred: np.ndarray) -> dict:
    if not ex:
        return None
    y = np.array([e["y"] for e in ex])
    out = {"n": int(len(ex)), "spearman": _spearman(pred, y), "mae": float(np.mean(np.abs(pred - y))),
           "sign_agree": float(np.mean(np.sign(pred) == np.sign(y))), "frac_harmful": float(np.mean(y > 0)),
           "med_abs_d": float(np.median(np.abs(y))), "auc_harmful_0.02": _auc(pred, y > 0.02),
           "auc_harmful_0.05": _auc(pred, y > 0.05)}
    # the recency heuristic: older (lower group) is cheaper to lose; rank correlation of -(group+1)/n_groups with y
    rec = np.array([-(e["group"] + 1) / max(e["n_groups"], 1) for e in ex])
    out["spearman_recency"] = _spearman(rec, y)
    out["auc_recency_0.02"] = _auc(rec, y > 0.02)
    eo = [(e["emb_offset_med"], e["emb_offset_mad"]) for e in ex if e.get("emb_offset_med") is not None]
    if eo:
        out["emb_offset_med"], out["emb_offset_mad"] = float(np.median([a for a, _b in eo])), float(np.median([b for _a, b in eo]))
    nz = [e["noise_med"] for e in ex if e.get("noise_med") is not None]
    if nz:
        out["noise_floor_med"] = float(np.median(nz))
        out["frac_above_noise"] = float(np.mean(np.abs(y) > 2 * np.median(nz)))
    return out


def train(label_dirs: list[str], out: str, epochs: int = 80, lr: float = 1e-3, val_frac: float = 0.2,
          future_weight: float = 0.5, hidden=(128, 64), residual_hidden=(32,), seed: int = 0, log=print) -> dict:
    import torch
    t0 = time.time()
    singles, multis = [], []
    for d in label_dirs:
        s, m = build_examples(Path(d), future_weight)
        log(f"{d}: {len(s)} single examples, {len(m)} multi examples")
        singles += s
        multis += m
    if not singles:
        raise SystemExit("no examples")
    tr, va = _split(singles, val_frac)
    X = np.array([e["x"] for e in tr]); y = np.array([e["y"] for e in tr])
    Xv = np.array([e["x"] for e in va]) if va else None; yv = np.array([e["y"] for e in va]) if va else None
    mu, sd = X.mean(0), X.std(0) + 1e-6
    model, best = _fit_mlp((X - mu) / sd, y, (Xv - mu) / sd if Xv is not None else None, yv, hidden, epochs, lr, seed, log)
    with torch.no_grad():
        pv = model(torch.from_numpy(((Xv - mu) / sd).astype(np.float32))).squeeze(-1).numpy() if Xv is not None else np.zeros(0)
        ptr = model(torch.from_numpy(((X - mu) / sd).astype(np.float32))).squeeze(-1).numpy()
    report = {"all": {"train": _report(tr, ptr), "val": _report(va, pv) if va else None}}
    for b in sorted({e["bench"] for e in singles}):
        iv = [i for i, e in enumerate(va) if e["bench"] == b]
        it = [i for i, e in enumerate(tr) if e["bench"] == b]
        report[b] = {"train": _report([tr[i] for i in it], ptr[it]) if it else None,
                     "val": _report([va[i] for i in iv], pv[iv]) if iv else None}
    for r in ("thumb_text", "text", "placeholder"):
        iv = [i for i, e in enumerate(va) if e["rep_to"] == r]
        report[f"to_{r}"] = _report([va[i] for i in iv], pv[iv]) if iv else None
    med_abs_d = {b: float(np.median([abs(e["y"]) for e in singles if e["bench"] == b])) for b in {e["bench"] for e in singles}}
    med_abs_d["all"] = float(np.median([abs(e["y"]) for e in singles]))

    # residual J_omega on multi rows: target = delta_multi - sum of single predictions
    res_model, res_report, rmu, rsd = None, None, None, None
    if len(multis) >= 50:
        R, ry = [], []
        for m in multis:
            xs = np.array([c[0] for c in m["changes"]])
            with torch.no_grad():
                sp = model(torch.from_numpy(((xs - mu) / sd).astype(np.float32))).squeeze(-1).numpy()
            R.append(residual_features(list(map(float, sp)), [(c[3], c[1], c[2]) for c in m["changes"]], m["n_slots"], m["n_groups"]))
            ry.append(m["y"] - float(sp.sum()))
        R, ry = np.array(R), np.array(ry)
        idx_tr = [i for i, m in enumerate(multis) if int(hashlib.sha1(m["episode"].encode()).hexdigest()[:8], 16) / 2 ** 32 >= val_frac]
        idx_va = [i for i in range(len(multis)) if i not in set(idx_tr)]
        rmu, rsd = R[idx_tr].mean(0), R[idx_tr].std(0) + 1e-6
        res_model, _ = _fit_mlp((R[idx_tr] - rmu) / rsd, ry[idx_tr], (R[idx_va] - rmu) / rsd if idx_va else None,
                                ry[idx_va] if idx_va else None, residual_hidden, epochs, lr, seed, log)
        with torch.no_grad():
            pr = res_model(torch.from_numpy(((R - rmu) / rsd).astype(np.float32))).squeeze(-1).numpy()
        def _r(ix):
            if not ix:
                return None
            return {"n": len(ix), "mae_additive": float(np.mean(np.abs(ry[ix]))),
                    "mae_with_residual": float(np.mean(np.abs(ry[ix] - pr[ix]))),
                    "spearman_residual": _spearman(pr[ix], ry[ix])}
        res_report = {"train": _r(idx_tr), "val": _r(idx_va), "n_multi": len(multis)}

    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), outp / "single.pt")
    if res_model is not None:
        torch.save(res_model.state_dict(), outp / "residual.pt")
    meta = {"feature_names": FEATURE_NAMES, "feature_mean": mu.tolist(), "feature_std": sd.tolist(), "hidden": list(hidden),
            "residual_hidden": list(residual_hidden), "residual_mean": rmu.tolist() if rmu is not None else None,
            "residual_std": rsd.tolist() if rsd is not None else None, "med_abs_d": med_abs_d,
            "label_dirs": label_dirs, "n_single": len(singles), "n_multi": len(multis), "n_train": len(tr), "n_val": len(va),
            "future_weight": future_weight, "val_frac": val_frac, "epochs": epochs, "lr": lr, "seed": seed,
            "best_val_mae": best, "report": report, "residual_report": res_report, "train_s": time.time() - t0,
            "label_rule": "d = (1-w) delta_t + w mean_{t'>t} delta_t' (w = future_weight when later rows exist, else 0); "
                          "delta = nll_per_tok(move) - nll_per_tok(ref state) at the same call and sampled state"}
    (outp / "meta.json").write_text(json.dumps(meta, indent=1))
    log(json.dumps({k: v for k, v in report.items()}, indent=1))
    if res_report:
        log(json.dumps(res_report, indent=1))
    log(f"saved -> {outp} ({time.time() - t0:.0f} s)")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--labels", nargs="+", required=True, help="label directories (labels.jsonl + meta.json)")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=80)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--val-frac", type=float, default=0.2)
    t.add_argument("--future-weight", type=float, default=0.5)
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.labels, a.out, epochs=a.epochs, lr=a.lr, val_frac=a.val_frac, future_weight=a.future_weight, seed=a.seed)


if __name__ == "__main__":
    main()
