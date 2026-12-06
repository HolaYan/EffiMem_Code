"""HistoryLearnedPolicy (hist_learned, v11, 2026-10-29): the paper's learned controller inside the InPlace shell.

Same outer framework as the text ladder (hist_text with text_in_budget: in-place replacement of history images,
one shared budget B, batched updates, nonzero placeholder cost); only the allocation layer changes. Every history
image has the candidate bank of paper §3.1 (non-expanding moves only):
    img  ->  thumb_text (a compact thumbnail, ~compact_frac of the image tokens, plus the verbatim text)
         ->  text (the verbatim screen / page text)  ->  placeholder
and a plan P assigns one rendering per slot. The controller scores plans with
    J(P) = D(P) + lambda * [ g_pre(L(P), U(P)) + K * g_read(L(P), o) ]                    (eq. planner)
    D(P) = sum of predicted signed losses d_psi(i, r_i) over changed slots (+ J_omega multi-item residual)
    U(P) = uncached tokens of the rewritten prompt: everything from the earliest changed slot on, plus the new
           observation (the cache prefix up to that slot is reused); L(P) = resulting prompt length
    g_pre / g_read from the fitted cost profile (vagent.controller.cost_model), o = observed output load
    lambda = lam * lambda0, lambda0 = typical |d| / (K * d g_read/dL * 1000 tokens): the price at which a typical
             single move's predicted loss equals the K-read saving of freeing 1000 tokens (recorded in store_state)
Controllers (`controller`):
    joint          enumerate `boundaries` earliest-edited slots b (slots before b frozen, b must change), beam-search
                   the later slots with total width `beam` and cost-bin diversity (`cost_bin` native tokens), prune
                   on exact accumulated cost + minimum remaining cost; finalists are scored exactly; no-op (when
                   admissible), the minimum-cost completion and the serial proposal are protected finalists
    serial_gate    the serial allocator prepares a nontrivial feasible proposal greedily (same d_psi, same K-read term,
                   no shared-prefill term in the ordering), then the proposal and no-op are compared with the complete J
    serial_ledger  CADOC-style: the proposal's per-call read saving accumulates in a ledger (no K multiplier, credited
                   once per call); it is committed when lambda * ledger >= D(P) + lambda * g_pre(P); ledger reset after
    fixed_batch    the InPlace-H allocator (evict only over budget, down to low_water * B, one rung per item per sweep)
                   with the learned loss as the order instead of the recency / re-acquire heuristic
Over budget (sum of costs > hard_cap * B) no-op is inadmissible and every controller commits a feasible plan; if no
plan fits (even all placeholders), the minimum-cost completion is taken and counted as `n_infeasible`.
Ablations: `residual: false` (J_omega off), `prefill_term: false` (no g_pre in J), `always_rewrite: true` (no-op never
protected while a legal edit exists), `compact_frac: 0` (no thumbnail rung), `scorer: relevance` (word-overlap relevance
of a slot's text with the task and recent actions, scaled to the signed predictor's typical magnitude, times the
fraction of the slot removed by the move; the residual is off with it).
Compact rung (`compact`, v12 2026-11-08):
    thumb   (default) a native thumbnail of the image at sqrt(compact_frac) of its model-input size
    pool    the pooled visual features of the training bank (vagent/vision/pooling.py): compact_frac 0.25 = pool2
            (tokens / 4), 0.0625 = pool4 (tokens / 16). In the prompt the rung is a MARKER PNG sized to the pooled
            grid (so every ledger counts exactly the pooled tokens); at the egress proxy (`transform_request`) every
            marker becomes an `image_embeds` part from the SERVED checkpoint's vision tower (`vision_model`, as
            hist_pool), and the other images of that request go as unpooled features (vLLM takes all raw or all
            embeds). This is the interface the vision-adapted checkpoints (B / C) were trained on, so the adapted
            reader and the learned controller can be combined (paper integration study).
Config:
    policy: hist_learned
    policy_cfg: {budget: 8000, old: xml_text|pdf_text, bench: androtmem, predictor: runs/controller/pred_qwen3vl8b,
                 cost_model: configs/controller/cost_qwen3vl8b_l40s.json, controller: joint, lam: 1.0, K: 4,
                 boundaries: 8, beam: 16, cost_bin: 64, compact_frac: 0.25, low_water: 0.5, keep_cropped: true,
                 compact: thumb|pool, vision_model: <served checkpoint dir> (pool), features: hf|zeros}
"""
from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

import numpy as np

from vagent.controller.cost_model import CostModel
from vagent.controller.features import (BENCHES, MoveContext, bench_name, features, overlap, residual_features, slot_infos,
                                        words)
from vagent.controller.predictor import Predictor
from vagent.core.types import Kind, Segment
from vagent.memory.history_images import PLACEHOLDER, _url_path
from vagent.memory.history_text import HistoryTextPolicy
from vagent.vision.features import embed_messages, get_provider, pooled_marker

CONTROLLERS = ("joint", "serial_gate", "serial_ledger", "fixed_batch")
SCORERS = ("signed", "relevance", "heuristic")   # heuristic: d = 0 for every move (InPlace-H order and sweeps)
COMPACTS = ("thumb", "pool")
POOL_FRACS = {0.25: 2, 0.0625: 4}   # compact_frac -> pooling scale (tokens / scale^2)
REL_REMOVED = {"img": 0.0, "thumb_text": 0.5, "text": 0.75, "placeholder": 1.0}   # relevance scorer: share removed


class _Item:
    __slots__ = ("key", "path", "seg", "group", "rep", "cost", "rungs", "pinned")

    def __init__(self, key, path, seg, group, rep, cost, rungs, pinned):
        self.key, self.path, self.seg, self.group, self.rep, self.cost, self.rungs, self.pinned = \
            key, path, seg, group, rep, cost, rungs, pinned


class HistoryLearnedPolicy(HistoryTextPolicy):
    name = "hist_learned"
    _shared: dict = {}   # predictor / cost-model path -> loaded object (one per process, many episodes)
    _shared_lock = threading.Lock()

    def __init__(self, env=None, bench: str = "", predictor: str = "", cost_model: str = "", controller: str = "joint",
                 lam: float = 1.0, lam0: float | None = None, K: int = 4, boundaries: int = 8, beam: int = 16,
                 cost_bin: int = 64, compact_frac: float = 0.25, residual: bool = True, prefill_term: bool = True,
                 always_rewrite: bool = False, scorer: str = "signed", hard_cap: float = 1.0, fixed_tokens: int = 800,
                 out_tokens: float | None = None, native_only: bool = False, rehearse: bool = False,
                 typical_d: float = 0.01, compact: str = "thumb", vision_model: str | None = None, features: str = "hf",
                 pool_device: str = "cuda", pool_cache: int = 512, pool_full_cache: int = 160, feature_dim: int = 64,
                 **cfg):
        """v11 baselines (2026-10-29), same shell and same cost model, different mechanism (paper tab:mechanisms):
        CADOC-adapt  = controller serial_ledger + scorer heuristic (cards = the text rung, timing = the ledger);
        TRACE-adapt  = controller fixed_batch + scorer relevance + native_only (image-only carrier: the thumbnail
                       is the only rung below the image; retirement in evidence order);
        Self-GC-adapt = controller serial_gate + scorer relevance + rehearse (the proposal is rehearsed on the
                       last agent reply: its NLL under the proposed prompt vs under the prompt the agent saw).
        `typical_d` stands in for the predictor's typical |d| when no predictor is loaded (lambda0, kappa)."""
        for k in ("convert", "min_text_chars", "progress_note", "full_text", "protect_recent", "thin_text", "final_restore",
                  "select", "rewrite", "text_in_budget", "keep_last", "links", "w_text", "oracle_state"):
            if k in cfg:
                raise ValueError(f"hist_learned does not take {k}")
        if not isinstance(cfg.get("budget"), int):
            raise ValueError("hist_learned needs an int budget")
        super().__init__(env=env, select="value", rewrite="batched", text_in_budget=True, **cfg)
        if not self.xml:
            raise ValueError("hist_learned needs old: xml_text | pdf_text (the source of the text rung)")
        if controller not in CONTROLLERS:
            raise ValueError(f"hist_learned.controller must be one of {CONTROLLERS}, got {controller!r}")
        if scorer not in SCORERS:
            raise ValueError(f"hist_learned.scorer must be one of {SCORERS}, got {scorer!r}")
        self.bench = bench_name(bench)
        if self.bench not in BENCHES:
            raise ValueError(f"hist_learned.bench must be one of {BENCHES} (got {bench!r})")
        if not cost_model:
            raise ValueError("hist_learned needs cost_model (json)")
        if scorer == "signed" and not predictor:
            raise ValueError("hist_learned.scorer signed needs predictor (directory); relevance / heuristic run without one")
        if native_only and float(compact_frac) <= 0:
            raise ValueError("hist_learned.native_only needs compact_frac > 0 (the thumbnail is the only rung below the image)")
        if rehearse and controller != "serial_gate":
            raise ValueError("hist_learned.rehearse is the serial_gate decision measured on the last reply (Self-GC-adapt)")
        if float(typical_d) <= 0:
            raise ValueError("hist_learned.typical_d must be > 0")
        if int(K) < 0 or int(boundaries) < 1 or int(beam) < 1 or int(cost_bin) < 1:
            raise ValueError("hist_learned: K >= 0, boundaries >= 1, beam >= 1, cost_bin >= 1")
        if not 0 <= float(compact_frac) < 1:
            raise ValueError("hist_learned.compact_frac must be in [0, 1): the share of image tokens kept by the thumbnail")
        if float(hard_cap) < 1:
            raise ValueError("hist_learned.hard_cap must be >= 1 (times the budget)")
        if float(lam) < 0:
            raise ValueError("hist_learned.lam must be >= 0 (times lambda0)")
        if compact not in COMPACTS:
            raise ValueError(f"hist_learned.compact must be one of {COMPACTS}, got {compact!r}")
        self.compact, self.pool_scale = compact, 0
        if compact == "pool":
            self.pool_scale = next((sc for fr, sc in POOL_FRACS.items() if abs(float(compact_frac) - fr) < 1e-9), 0)
            if not self.pool_scale:
                raise ValueError(f"hist_learned.compact pool needs compact_frac in {sorted(POOL_FRACS)} (pool2 / pool4)")
            if features == "hf" and not vision_model:
                raise ValueError("hist_learned.compact pool needs vision_model (the served checkpoint) for features: hf")
        self.vision_model, self.features, self.pool_device = vision_model, features, pool_device
        self.pool_cache, self.pool_full_cache, self.feature_dim = int(pool_cache), int(pool_full_cache), int(feature_dim)
        self._marker_info: dict[str, tuple[str, int, tuple]] = {}   # marker path -> (image path, scale, grid)
        self.n_embeds_sent = self.n_full_embeds_sent = self.n_transformed_calls = 0
        self.transform_s = 0.0
        self.controller, self.scorer = controller, scorer
        self.pred = self._load(predictor, Predictor.load) if predictor else None
        self.cost = self._load(cost_model, CostModel.load)
        self.native_only, self.rehearse = bool(native_only), bool(rehearse)
        self.K, self.boundaries, self.beam, self.cost_bin = int(K), int(boundaries), int(beam), int(cost_bin)
        self.compact_frac = float(compact_frac)
        self.thumb_scale = math.sqrt(self.compact_frac) if self.compact_frac > 0 else 0.0
        self.residual = bool(residual) and scorer == "signed"
        self.prefill_term, self.always_rewrite, self.hard_cap = bool(prefill_term), bool(always_rewrite), float(hard_cap)
        self.fixed_tokens = int(fixed_tokens)
        self.o_load = float(out_tokens) if out_tokens is not None else self.cost.out_load(self.bench)
        typical = self.pred.typical_magnitude(self.bench) if self.pred is not None else float(typical_d)
        slope = self.cost.read_slope(self.o_load)
        self.lam0 = float(lam0) if lam0 is not None else (typical / max(max(self.K, 1) * slope * 1000.0, 1e-9))
        self.lam = float(lam) * self.lam0
        self.typical_d = typical
        # bookkeeping
        self._ctx: dict | None = None
        self._ttok_text: dict[str, int] = {}
        self._thumbs: dict[str, Segment] = {}      # image segment id -> thumbnail segment
        self._composites: dict[str, Segment] = {}  # image segment id -> thumb_text composite text segment
        self._ledger = 0.0
        self.n_decisions = self.n_noop = self.n_rewrites = self.n_forced = self.n_infeasible = self.n_search_fail = 0
        self.n_finalists = self.n_changes = self.n_thumb_rungs = self.n_ledger_commits = 0
        self.search_s = 0.0
        self.pred_D_sum = 0.0
        self.last_decision: dict | None = None
        # rehearsal (Self-GC-adapt): the runner sets episode_ctx (EpisodeCtx with .last_agent) and the aux LLM url
        self.episode_ctx = None
        self._scorer_obj = None
        self.n_rehearsals = self.n_rehearsal_reject = self.n_rehearsal_fail = self.n_rehearsal_slots = 0
        self.rehearse_s = 0.0
        self.rehearse_prompt_tokens = 0
        tag = f"+learned({controller},{scorer}" + (",native" if self.native_only else "") + (",rehearse" if self.rehearse else "") + \
            (",pool" if self.compact == "pool" else "") + ","
        self.implicit_evict_reason = self.implicit_evict_reason.replace("+text(", tag)

    @property
    def needs_aux_llm(self) -> bool:
        return self.rehearse

    aux_usage = "rehearse"   # usage_id of the scoring requests (vagent/core/llm.py REHEARSE_FIELDS)

    @classmethod
    def _load(cls, path: str, loader):
        with cls._shared_lock:
            if path not in cls._shared:
                cls._shared[path] = loader(path)
            return cls._shared[path]

    # ---- rungs -----------------------------------------------------------------------------------------------
    def _thumb(self, seg: Segment) -> Segment | None:
        """The compact thumbnail segment of a history image (registered once; `compact_frac` of its tokens)."""
        if self.thumb_scale <= 0:
            return None
        with self._tlock:
            if seg.id in self._thumbs:
                return self._thumbs[seg.id]
        if self.compact == "pool":
            return self._pool_marker(seg)
        from PIL import Image

        from vagent.core.vision import smart_resize
        v = self._vision
        with Image.open(seg.image_path) as im:
            w, h = im.size
            rh, rw = smart_resize(h, w, int(v.get("patch_size", 16)) * int(v.get("merge_size", 2)),
                                  int(v.get("min_pixels", 3136)), int(v.get("max_pixels", 1003520)))
            tw, th = max(1, round(rw * self.thumb_scale)), max(1, round(rh * self.thumb_scale))
            out_dir = Path(getattr(self.env, "media_dir", Path(seg.image_path).parent))
            dst = out_dir / f"compact{int(self.compact_frac * 100):02d}_{seg.id.replace('/', '_')}.png"
            if not dst.exists():
                im.convert("RGB").resize((tw, th), Image.LANCZOS).save(dst)
        mem = Segment(id=f"{seg.id}@compact", kind=Kind.OBS_IMAGE, step=seg.step, image_path=str(dst.resolve()),
                      meta={"thumb_of": seg.id, "size": [tw, th], "compact_frac": self.compact_frac,
                            "gold_pos": (seg.meta or {}).get("gold_pos"), **({"page": seg.meta["page"]} if "page" in (seg.meta or {}) else {})})
        self.env.registry.register(mem)
        with self._tlock:
            self._thumbs[seg.id] = mem
        return mem

    def _pool_marker(self, seg: Segment) -> Segment | None:
        """compact: pool - the marker of the image pooled by `pool_scale` (None: the level has too few tokens, so
        this image has no compact rung). Registered once; the memory log sees it like a thumbnail (thumb_of)."""
        out_dir = Path(getattr(self.env, "media_dir", Path(seg.image_path).parent))
        dst = out_dir / f"compact{int(self.compact_frac * 100):02d}_pool{self.pool_scale}_{seg.id.replace('/', '_')}.png"
        g = pooled_marker(seg.image_path, self.pool_scale, self._vision, dst)
        mem = None
        if g is not None:
            mem = Segment(id=f"{seg.id}@compact", kind=Kind.OBS_IMAGE, step=seg.step, image_path=str(dst.resolve()),
                          meta={"thumb_of": seg.id, "pooled_from": seg.id, "scale": self.pool_scale, "grid": list(g),
                                "compact_frac": self.compact_frac, "gold_pos": (seg.meta or {}).get("gold_pos"),
                                **({"page": seg.meta["page"]} if "page" in (seg.meta or {}) else {})})
            self.env.registry.register(mem)
        with self._tlock:
            self._thumbs[seg.id] = mem
            if mem is not None:
                self._marker_info[mem.image_path] = (seg.image_path, self.pool_scale, g)
        return mem

    # ---- egress (compact: pool): markers -> image_embeds -------------------------------------------------------
    def _provider(self):
        return get_provider(self.features, self.vision_model, device=self.pool_device, vision=self._vision,
                            cache_items=self.pool_cache, dim=self.feature_dim, scales=(self.pool_scale,),
                            full_cache_items=self.pool_full_cache)

    def transform_request(self, req: dict) -> tuple[dict, int]:
        """compact: pool - as hist_pool.transform_request (every marker -> pooled features of its source image from
        the served checkpoint's vision tower; the request's other images -> unpooled features). Other compact
        kinds leave the request as it is."""
        if self.compact != "pool":
            return req, 0
        with self._tlock:
            info = dict(self._marker_info)
        if not info:
            return req, 0
        t0 = time.time()
        new_msgs, n_slots, n_pooled = embed_messages(req.get("messages") or [], info, self._provider(), who="hist_learned")
        if not n_pooled:
            return req, 0
        with self._tlock:
            self.n_embeds_sent += n_pooled
            self.n_full_embeds_sent += n_slots - n_pooled
            self.n_transformed_calls += 1
            self.transform_s += time.time() - t0
        return {**req, "messages": new_msgs}, n_slots

    def _composite(self, seg: Segment) -> Segment | None:
        """thumb_text rung: a text segment carrying the thumbnail path (rendered as thumbnail image + text);
        native_only: the thumbnail alone (an image-kind rung)."""
        if self.native_only:
            return self._thumb(seg)
        with self._tlock:
            if seg.id in self._composites:
                return self._composites[seg.id]
        th = self._thumb(seg)
        if th is None:
            return None
        txt = self._summary(seg)
        if txt is None:
            return th   # no text: a thumbnail-only image rung
        text = txt.text.replace("[earlier ", "[thumbnail above: earlier ", 1)
        mem = Segment(id=f"{seg.id}@thumbtext", kind=Kind.OBS_TEXT, step=seg.step, text=text,
                      meta={"thumb_text_of": seg.id, "thumb_path": th.image_path, **({"page": seg.meta["page"]} if "page" in (seg.meta or {}) else {})})
        self.env.registry.register(mem)
        with self._tlock:
            self._composites[seg.id] = mem
        return mem

    def _rung_list(self, path: str, by_path: dict) -> list[tuple[str, int]]:
        """[(rep, cost)] of the rungs below the image, richest first: thumb_text (if compact), text (if any), placeholder."""
        seg = by_path.get(path)
        out = []
        if self.native_only:   # image-only carrier: thumbnail, then placeholder (the renderer still needs the slot's
            if seg is not None:  # text to exist: a slot without any text goes straight to the placeholder)
                th = self._thumb(seg)
                if th is not None:
                    out.append(("thumb_text", self._img_tokens(th.image_path)))
            out.append(("placeholder", self._placeholder_tokens()))
            return out
        tt = self._text_tokens(path, by_path) if seg is not None else 0
        if seg is not None and self.thumb_scale > 0:
            th = self._thumb(seg)
            if th is not None:
                out.append(("thumb_text", self._img_tokens(th.image_path) + tt))
        if tt > 0:
            out.append(("text", tt))
        out.append(("placeholder", self._placeholder_tokens()))
        return out

    def _ladder(self, path: str, by_path: dict) -> list[int]:
        return [c for r, c in self._rung_list(path, by_path) if r != "placeholder"]

    def _text_for(self, seg: Segment) -> Segment:
        p = seg.image_path
        rungs = [r for r, _c in self._rung_list(p, self._segments_by_path()) if r != "placeholder"]
        lvl = self._level.get(p, len(rungs) - 1)
        rep = rungs[min(lvl, len(rungs) - 1)] if rungs else "text"
        if rep == "thumb_text":
            comp = self._composite(seg)
            if comp is not None:
                return comp
        return self._summaries[seg.id]

    def _text_segments(self) -> list:
        with self._tlock:
            return super()._text_segments() + list(self._composites.values())

    # ---- per-call context from the view ------------------------------------------------------------------------
    def _tok(self, text: str) -> int:
        if not text:
            return 0
        n = self._ttok_text.get(text)
        if n is None:
            n = self._count_text(text)
            if len(self._ttok_text) < 4096:
                self._ttok_text[text] = n
        return n

    def _event_text(self, ev) -> str:
        from openhands.sdk import TextContent
        parts = []
        obs = getattr(ev, "observation", None)
        if obs is not None and hasattr(obs, "content"):
            parts += [c.text for c in obs.content if isinstance(c, TextContent)]
        msg = getattr(ev, "llm_message", None)
        if msg is not None:
            c = getattr(msg, "content", None)
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                parts += [x.text for x in c if isinstance(x, TextContent)]
            for tc in (getattr(msg, "tool_calls", None) or []):
                try:
                    parts.append(json.dumps(getattr(tc, "arguments", None) or getattr(getattr(tc, "function", None), "arguments", "") or ""))
                except Exception:
                    pass
        return "\n".join(parts)

    def _context_of(self, view) -> dict:
        from openhands.sdk import ImageContent
        events = list(view.events)
        tok = [self._tok(self._event_text(ev)) for ev in events]
        img_events, assistant = [], []
        for i, ev in enumerate(events):
            content, _ = self._content_of(ev)
            if content and any(isinstance(c, ImageContent) for c in content):
                img_events.append(i)
            msg = getattr(ev, "llm_message", None)
            if msg is not None and getattr(msg, "role", "assistant") == "assistant":
                c = getattr(msg, "content", None)
                t = c if isinstance(c, str) else " ".join(getattr(x, "text", "") for x in (c or []) if hasattr(x, "text"))
                if t:
                    assistant.append(t)
        suffix = [0] * (len(events) + 1)
        for i in range(len(events) - 1, -1, -1):
            suffix[i] = suffix[i + 1] + tok[i]
        by_path = self._segments_by_path()
        cur_img, cur_pages = 0, set()
        if img_events:
            content, _ = self._content_of(events[img_events[-1]])
            for c in content:
                if isinstance(c, ImageContent):
                    for u in c.image_urls:
                        p = _url_path(u)
                        cur_img += self._img_tokens(p)
                        sg = by_path.get(p) if p else None
                        if sg is not None and (sg.meta or {}).get("page") is not None:
                            cur_pages.add((sg.meta.get("doc_id"), sg.meta.get("page")))
        return {"txt_after": {ei: suffix[ei + 1] for ei in img_events}, "total_text": suffix[0], "cur_img": cur_img,
                "cur_pages": cur_pages, "assistant": assistant[-2:], "n_img_events": len(img_events)}

    def filter_view(self, view):
        self._ctx = self._context_of(view)
        return super().filter_view(view)

    # ---- scoring ------------------------------------------------------------------------------------------------
    def _items(self, items: list, path_of: dict, by_path: dict) -> list[_Item]:
        """The history items with their current rendering, cost and rungs below (parent state structures)."""
        ph = self._placeholder_tokens()
        groups = sorted({k[0] for k, _t in items})
        gidx = {ei: g for g, ei in enumerate(groups)}
        cropped = set()
        if self.keep_cropped:
            cropped = {(m.get("doc_id"), m.get("page")) for sg in by_path.values() for m in [sg.meta or {}]
                       if m.get("crop") is not None and m.get("page") is not None}
        out = []
        for key, t in items:
            p = path_of[key]
            if p is None:
                continue
            seg = by_path.get(p)
            rungs = self._rung_list(p, by_path)
            if p in self._held:
                rep, cost = "img", t
            elif p in self._as_text:
                below = [r for r in rungs if r[0] != "placeholder"]
                lvl = min(self._level.get(p, 0), len(below) - 1) if below else 0
                rep, cost = below[lvl] if below else ("placeholder", ph)
            elif p in self._dropped:
                rep, cost = "placeholder", ph
            else:   # not admitted yet (scores are computed before the batch admits new images): an image
                rep, cost = "img", t
            m = (seg.meta or {}) if seg is not None else {}
            pinned = bool(cropped) and m.get("crop") is None and m.get("page") is not None and \
                (m.get("doc_id"), m.get("page")) in cropped
            out.append(_Item(key, p, seg, gidx[key[0]], rep, cost, rungs, pinned))
        return out

    def _moves(self, it: _Item) -> list[tuple[str, int]]:
        if it.rep == "placeholder":
            return []
        order = [r for r, _c in it.rungs]
        if it.rep == "img":
            below = it.rungs
        else:
            below = it.rungs[order.index(it.rep) + 1:] if it.rep in order else []
        if it.pinned and any(r == "text" for r, _c in it.rungs):
            below = [b for b in below if b[0] != "placeholder"]   # keep_cropped: its text never drops
        return [(r, c) for r, c in below if c <= it.cost]

    def _predict(self, ents: list[_Item], moves: dict[int, list[tuple[str, int]]], by_path: dict, L_S: float) -> dict:
        """{(i, rep): predicted signed loss} for every candidate move (one batched forward)."""
        ctx = self._ctx or {}
        task_words = words(self._task_text())
        last_words = words((ctx.get("assistant") or [""])[-1])
        slots = []
        for it in ents:
            m = (it.seg.meta or {}) if it.seg is not None else {}
            is_doc = m.get("page") is not None
            sm = self._summary(it.seg) if it.seg is not None else None
            cov, jac = overlap(words(sm.text) if sm is not None else set(), task_words, last_words)
            slots.append({"group": it.group, "is_doc": is_doc, "is_crop": is_doc and m.get("crop") is not None,
                          "page": (m.get("doc_id"), m.get("page")) if is_doc else None,
                          "img_tokens": self._img_tokens(it.path), "text_tokens": self._text_tokens(it.path, by_path),
                          "near_dup_next": False, "cov_task": cov, "jacc_last": jac})
        for i in range(len(ents) - 1):
            if not slots[i]["is_doc"]:
                slots[i]["near_dup_next"] = self._near_dup(ents[i].path, ents[i + 1].path, thr=4)
        infos = slot_infos(slots)
        n_groups = int(ctx.get("n_img_events") or (max((it.group for it in ents), default=-1) + 2))
        mctx = MoveContext(bench=self.bench, n_slots=len(ents), n_groups=n_groups, prompt_tokens=L_S,
                           current_pages=ctx.get("cur_pages") or set())
        frac_comp = sum(1 for it in ents if it.rep != "img") / max(len(ents), 1)
        keys, rows = [], []
        for i, it in enumerate(ents):
            for rep, cost in moves.get(i, []):
                keys.append((i, rep))
                rows.append(features(mctx, infos[i], it.rep, rep, it.cost, cost, frac_comp, True))
        if not rows:
            return {}
        if self.scorer == "heuristic":
            return {k: 0.0 for k in keys}
        if self.scorer == "signed":
            pred = self.pred.predict(rows)
            return {k: float(v) for k, v in zip(keys, pred)}
        # relevance: word overlap of the slot's text with the task + recent assistant text, times the share removed
        q = words(self._task_text() + " " + " ".join(ctx.get("assistant") or []))
        rel = {}
        for i, it in enumerate(ents):
            sm = self._summary(it.seg) if it.seg is not None else None
            w = words(sm.text) if sm is not None else set()
            rel[i] = (len(w & q) / len(w | q)) if (w and q) else 0.0
        raw = {k: rel[k[0]] * max(REL_REMOVED[k[1]] - REL_REMOVED.get(ents[k[0]].rep, 0.0), 0.0) for k in keys}
        mean = float(np.mean(list(raw.values()))) if raw else 0.0
        kappa = self.typical_d / max(mean, 1e-3)
        return {k: kappa * v for k, v in raw.items()}

    def _online_values(self, items: list, path_of: dict, by_path: dict) -> dict:
        """fixed_batch: the InPlace-H sweep order = predicted loss of each item's next rung down (least harmful first).
        Other controllers do their own allocation and ignore these scores."""
        if self.controller != "fixed_batch":
            return {}
        ents = self._items(items, path_of, by_path)
        moves = {i: self._moves(it)[:1] for i, it in enumerate(ents)}
        ctx = self._ctx or {}
        L_S = self.fixed_tokens + ctx.get("total_text", 0) + ctx.get("cur_img", 0) + sum(it.cost for it in ents)
        d = self._predict(ents, moves, by_path, L_S)
        return {it.key: d.get((i, moves[i][0][0]), 0.0) for i, it in enumerate(ents) if moves.get(i)}

    # ---- objective ----------------------------------------------------------------------------------------------
    def _D(self, ents: list[_Item], plan: dict[int, tuple[str, int]], d: dict) -> float:
        if not plan:
            return 0.0
        singles = [d.get((i, r), 0.0) for i, (r, _c) in plan.items()]
        tot = float(sum(singles))
        if self.residual and len(plan) >= 2 and self.pred is not None and self.pred.residual_model is not None:
            n_groups = max((it.group for it in ents), default=0) + 2
            rf = residual_features(singles, [(i, ents[i].cost, c) for i, (_r, c) in plan.items()], len(ents), n_groups)
            tot += float(self.pred.residual([rf])[0])
        return tot

    def _cost_terms(self, ents: list[_Item], plan: dict[int, tuple[str, int]], total: float, L_S: float) -> tuple[float, float, float]:
        """(L(P), U(P), serving seconds) of a plan; U counts the new observation plus everything from the earliest
        changed slot on (the prefix before it stays cached)."""
        ctx = self._ctx or {}
        cur_img = ctx.get("cur_img", 0)
        txt_after = ctx.get("txt_after") or {}
        new_total = total - sum(ents[i].cost - c for i, (_r, c) in plan.items())
        L_P = L_S - (total - new_total)
        if plan:
            b = min(plan)
            after = txt_after.get(ents[b].key[0], 0)
            U = cur_img + after + sum((plan[i][1] if i in plan else ents[i].cost) for i in range(b, len(ents)))
        else:
            last = ents[-1].key[0] if ents else None
            U = cur_img + (txt_after.get(last, 0) if last is not None else 0)
        serve = (self.cost.pre(L_P, U) if self.prefill_term else 0.0) + self.K * self.cost.read(L_P, self.o_load)
        return L_P, U, serve

    def _J(self, ents, plan, d, total, L_S) -> tuple[float, float, float, float]:
        D = self._D(ents, plan, d)
        L_P, U, serve = self._cost_terms(ents, plan, total, L_S)
        return D + self.lam * serve, D, U, L_P

    # ---- plan construction --------------------------------------------------------------------------------------
    def _min_cost_plan(self, ents, moves) -> dict:
        return {i: min(mv, key=lambda x: x[1]) for i, mv in moves.items() if mv}

    def _h_proposal(self, ents, moves, total, B) -> dict:
        """InPlace-H's own proposal (scorer heuristic): oldest first, one rung down per item per sweep, until the
        history is at or below low_water * B; empty when it already is (CADOC-adapt: the ledger times the commit
        of this proactive compaction when under budget; over budget it is forced like every controller)."""
        target = self.low_water * B
        plan: dict[int, tuple[str, int]] = {}
        level = {i: -1 for i in moves}
        now = total
        while now > target:
            moved = False
            for i in range(len(ents)):
                if now <= target:
                    break
                mv = moves.get(i) or []
                j = level[i] + 1
                if j >= len(mv):
                    continue
                prev = ents[i].cost if j == 0 else mv[j - 1][1]
                plan[i] = mv[j]
                level[i] = j
                now -= prev - mv[j][1]
                moved = True
            if not moved:
                break
        return plan

    def _serial_proposal(self, ents, moves, d, total, B, L_S) -> dict:
        """Greedy: the move with the best marginal objective per token saved (loss + K-read saving, no prefill term),
        repeated while over the target (low_water * B when over budget) or while moves still pay for themselves."""
        if self.scorer == "heuristic":
            return self._h_proposal(ents, moves, total, B)
        target = self.low_water * B if total > B else B
        plan: dict[int, tuple[str, int]] = {}
        now, L = total, L_S
        while True:
            best = None
            for i, mv in moves.items():
                if i in plan:
                    continue
                for rep, c in mv:
                    dc = ents[i].cost - c
                    if dc <= 0:
                        continue
                    m = d.get((i, rep), 0.0) + self.lam * self.K * (self.cost.read(L - dc, self.o_load) - self.cost.read(L, self.o_load))
                    sc = m / dc
                    if best is None or sc < best[0]:
                        best = (sc, m, i, rep, c, dc)
            if best is None:
                break
            sc, m, i, rep, c, dc = best
            if now <= target and m >= 0:
                break
            plan[i] = (rep, c)
            now -= dc
            L -= dc
        if not plan and moves:   # nontrivial: the single least harmful move
            cands = [(d.get((i, rep), 0.0), i, rep, c) for i, mv in moves.items() for rep, c in mv]
            if cands:
                _dd, i, rep, c = min(cands)
                plan[i] = (rep, c)
        return plan

    def _beam_search(self, ents, moves, d, total, B, L_S) -> tuple[list[dict], int]:
        """Joint search over boundaries; returns (feasible finalists, number of partial plans scored)."""
        n = len(ents)
        movable = [i for i in range(n) if moves.get(i)]
        if not movable:
            return [], 0
        suffix_min = [0.0] * (n + 1)   # minimum cost of slots >= i
        for i in range(n - 1, -1, -1):
            mv = moves.get(i)
            suffix_min[i] = suffix_min[i + 1] + (min(c for _r, c in mv) if mv else ents[i].cost)
        if self.boundaries >= len(movable):
            bounds = movable
        else:
            bounds = sorted({movable[round(k * (len(movable) - 1) / (self.boundaries - 1))] for k in range(self.boundaries)})
        slope = self.lam * self.K * self.cost.read_slope(self.o_load)
        finalists, scored = [], 0
        for b in bounds:
            prefix = sum(ents[i].cost for i in range(b))
            beam = []
            for rep, c in moves[b]:
                if prefix + c + suffix_min[b + 1] <= B:
                    beam.append(({b: (rep, c)}, prefix + c, d.get((b, rep), 0.0)))
            for i in range(b + 1, n):
                if not beam:
                    break
                opts = [(None, ents[i].cost, 0.0)] + [(rep, c, d.get((i, rep), 0.0)) for rep, c in moves.get(i, [])]
                new = []
                for plan, cost, D in beam:
                    for rep, c, dd in opts:
                        cost2 = cost + c
                        if cost2 + suffix_min[i + 1] > B:
                            continue
                        new.append(({**plan, i: (rep, c)} if rep else plan, cost2, D + dd))
                scored += len(new)
                if len(new) > self.beam:   # cost-bin diversity: the best of every bin first, then by score
                    new.sort(key=lambda x: x[2] + slope * x[1])
                    seen, keep, rest = set(), [], []
                    for x in new:
                        bn = int(x[1] // self.cost_bin)
                        (keep if bn not in seen else rest).append(x)
                        seen.add(bn)
                    new = (keep + rest)[:self.beam]
                beam = new
            finalists += [plan for plan, _c, _D in beam]
        return finalists, scored

    # ---- the decision -------------------------------------------------------------------------------------------
    def _decide(self, ents, moves, d, total, B, L_S) -> tuple[dict, dict]:
        info = {"controller": self.controller, "total": total, "budget": B, "n_items": len(ents),
                "n_movable": sum(1 for v in moves.values() if v)}
        over = total > self.hard_cap * B
        noop_ok = (not over) and not (self.always_rewrite and any(moves.values()))
        info["forced"] = over
        if not any(moves.values()):
            info["kind"] = "noop_no_moves"
            return {}, info
        serial = self._serial_proposal(ents, moves, d, total, B, L_S)
        J0 = self._J(ents, {}, d, total, L_S)
        info["J_noop"] = J0[0]
        if self.controller == "joint":
            finalists, scored = self._beam_search(ents, moves, d, total, B, L_S)
            info["n_scored"] = scored
            cands = list(finalists)
            mc = self._min_cost_plan(ents, moves)
            protected = [mc, serial] + ([{}] if noop_ok else [])
            feas = [p for p in cands + protected if (p == {} or self._fits(ents, p, total, B))]
            if not feas:
                self.n_infeasible += 1
                info["kind"] = "infeasible_min_cost"
                return mc, {**info, "J": self._J(ents, mc, d, total, L_S)[0]}
            if not any(self._fits(ents, p, total, B) for p in cands) and not noop_ok:
                self.n_search_fail += 1
            best, bestJ = None, None
            for p in feas:
                J = self._J(ents, p, d, total, L_S)
                if bestJ is None or J[0] < bestJ[0]:
                    best, bestJ = p, J
            self.n_finalists += len(feas)
            info.update({"kind": "joint", "n_finalists": len(feas), "J": bestJ[0], "D": bestJ[1], "U": bestJ[2], "L": bestJ[3]})
            return best, info
        # serial controls
        if not serial:
            info["kind"] = "noop_no_proposal"
            return {}, info
        if not self._fits(ents, serial, total, B):
            mc = self._min_cost_plan(ents, moves)
            if not self._fits(ents, mc, total, B):
                self.n_infeasible += 1
                info["kind"] = "infeasible_min_cost"
                return mc, info
            serial = mc
        JP = self._J(ents, serial, d, total, L_S)
        info.update({"J": JP[0], "D": JP[1], "U": JP[2], "L": JP[3]})
        if not noop_ok:
            info["kind"] = "forced"
            self._ledger = 0.0
            return serial, info
        if self.controller == "serial_gate":
            if self.rehearse:
                meas = self._rehearse(ents, serial, d)
                if meas is not None:
                    D_m, n_meas = meas
                    serve_P = self._cost_terms(ents, serial, total, L_S)[2]
                    serve_0 = self._cost_terms(ents, {}, total, L_S)[2]
                    commit = D_m + self.lam * serve_P < self.lam * serve_0
                    if not commit:
                        self.n_rehearsal_reject += 1
                    info.update({"D_measured": D_m, "n_measured": n_meas,
                                 "kind": "rehearse_commit" if commit else "rehearse_reject"})
                    return (serial if commit else {}), info
                info["rehearsed"] = False
            commit = JP[0] < J0[0]
            info["kind"] = "gate_commit" if commit else "gate_noop"
            return (serial if commit else {}), info
        # serial_ledger
        L_P = JP[3]
        saving = self.cost.read(L_S, self.o_load) - self.cost.read(L_P, self.o_load)
        self._ledger += max(saving, 0.0)
        pre = self.cost.pre(L_P, JP[2]) if self.prefill_term else 0.0
        commit = self.lam * self._ledger >= JP[1] + self.lam * pre
        info.update({"ledger": self._ledger, "kind": "ledger_commit" if commit else "ledger_wait"})
        if commit:
            self._ledger = 0.0
            self.n_ledger_commits += 1
        return (serial if commit else {}), info

    # ---- rehearsal (Self-GC-adapt) ---------------------------------------------------------------------------------
    def _parts_for(self, seg: Segment, rep: str, like: dict) -> list[dict] | None:
        """OpenAI content parts of one history slot at rung `rep`, in the shape of the recorded image part `like`."""
        def img(path):
            return {**like, "image_url": {**(like.get("image_url") or {}), "url": Path(path).as_uri()}}
        if rep == "placeholder":
            return [{"type": "text", "text": PLACEHOLDER}]
        if rep == "text":
            mem = self._summary(seg)
            return [{"type": "text", "text": mem.text}] if mem is not None else None
        if rep == "thumb_text":
            comp = self._composite(seg)
            if comp is None:
                return None
            tp = (comp.meta or {}).get("thumb_path")
            if tp:
                return [img(tp), {"type": "text", "text": comp.text}]
            if comp.image_path and not comp.text:
                return [img(comp.image_path)]
            return [{"type": "text", "text": comp.text}]
        return None

    def _locate(self, msgs: list[dict], it: _Item) -> tuple[int, int, int, dict] | None:
        """(message, first part, n parts, an image part to copy the shape from) of slot `it` as it stands in the
        recorded prompt: an image part (rep img), or its current text (and thumbnail) parts. None: not found."""
        last_img_msg = max((mi for mi, m in enumerate(msgs) if isinstance(m.get("content"), list)
                            for part in m["content"] if isinstance(part, dict) and part.get("type") == "image_url"), default=-1)
        like = None
        for mi, m in enumerate(msgs):
            c = m.get("content")
            if not isinstance(c, list):
                continue
            for pi, part in enumerate(c):
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "image_url":
                    like = like or part
                    if it.rep == "img" and mi != last_img_msg and _url_path((part.get("image_url") or {}).get("url") or "") == it.path:
                        return mi, pi, 1, part
                elif part.get("type") == "text" and it.rep in ("text", "thumb_text") and it.seg is not None:
                    cur = self._text_for(it.seg)
                    if cur.text and part.get("text") == cur.text:
                        tp = (cur.meta or {}).get("thumb_path")
                        prev = c[pi - 1] if pi > 0 and isinstance(c[pi - 1], dict) else None
                        if tp and prev is not None and prev.get("type") == "image_url" and \
                                _url_path((prev.get("image_url") or {}).get("url") or "") == str(Path(tp).resolve()):
                            return mi, pi - 1, 2, prev
                        return mi, pi, 1, like or {"type": "image_url", "image_url": {}}
        return None

    def _nll(self, messages: list[dict], tools: list | None, reply: dict) -> dict | None:
        """Reference-output NLL of `reply` under `messages` through the aux (rehearse) proxy url; tests stub this."""
        if self.aux_llm is None:
            return None
        if self._scorer_obj is None:
            from vagent.labels.nll import NLLScorer, tokenizer_for
            base, model = self.aux_llm
            base = base[:-3] if base.endswith("/v1") else base
            self._scorer_obj = NLLScorer(base, model, tokenizer_for("chars" if self.text_tokenizer == "approx" else self.text_tokenizer))
        try:
            return self._scorer_obj.score(messages, tools, reply)
        except Exception as e:
            return {"ok": False, "error": repr(e)[:300]}

    def _rehearse(self, ents, plan: dict, d: dict) -> tuple[float, int] | None:
        """Self-GC-adapt: measure the proposal on the last agent reply. The recorded prompt of the last agent call
        (what the model saw, rendered under the current state) is rewritten slot by slot to the proposed rungs and
        the reply's NLL per token is scored under both prompts; slots that cannot be rewritten (the then-current
        observation, slots not in that prompt) contribute their predicted d. Returns (delta nats per reply token,
        number of measured slots) or None when nothing could be measured (the gate then uses the prediction)."""
        import copy
        la = getattr(self.episode_ctx, "last_agent", None) if self.episode_ctx is not None else None
        if not plan or not la or not la.get("messages") or not la.get("reply"):
            return None
        msgs = la["messages"]
        repl, d_rest = {}, 0.0
        for i, (rep, _c) in plan.items():
            it = ents[i]
            loc = self._locate(msgs, it) if it.seg is not None else None
            parts = self._parts_for(it.seg, rep, loc[3]) if loc is not None else None
            if parts is None:
                d_rest += d.get((i, rep), 0.0)
                continue
            repl[(loc[0], loc[1])] = (loc[2], parts)
        if not repl:
            return None
        new = copy.deepcopy(msgs)
        for (mi, pi), (n, parts) in sorted(repl.items(), reverse=True):
            new[mi]["content"][pi:pi + n] = parts
        t0 = time.perf_counter()
        base = self._nll(msgs, la.get("tools"), la["reply"])
        prop = self._nll(new, la.get("tools"), la["reply"]) if base and base.get("ok") else None
        self.rehearse_s += time.perf_counter() - t0
        self.n_rehearsals += 1
        if not (base and base.get("ok") and prop and prop.get("ok")):
            self.n_rehearsal_fail += 1
            return None
        self.n_rehearsal_slots += len(repl)
        self.rehearse_prompt_tokens += int(base.get("prompt_tokens") or 0) + int(prop.get("prompt_tokens") or 0)
        return float(prop["nll_per_tok"] - base["nll_per_tok"]) + d_rest, len(repl)

    def _fits(self, ents, plan, total, B) -> bool:
        return total - sum(ents[i].cost - c for i, (_r, c) in plan.items()) <= B

    # ---- the allocation layer -----------------------------------------------------------------------------------
    def _batched_keep_shared(self, items: list, path_of: dict, budget: int, scores: dict) -> tuple[set, int]:
        if self.controller == "fixed_batch":
            return super()._batched_keep_shared(items, path_of, budget, scores)
        t0 = time.perf_counter()
        by_path = self._segments_by_path()
        text_gone, evicted = [], 0
        with self._lock:
            for key, _t in items:
                p = path_of[key]
                if p is not None and p not in self._seen:
                    self._seen.add(p)
                    self._held.add(p)
            ents = self._items(items, path_of, by_path)
            total = sum(it.cost for it in ents)
            moves = {i: self._moves(it) for i, it in enumerate(ents)}
            ctx = self._ctx or {}
            L_S = self.fixed_tokens + ctx.get("total_text", 0) + ctx.get("cur_img", 0) + total
            d = self._predict(ents, moves, by_path, L_S) if any(moves.values()) else {}
            plan, info = self._decide(ents, moves, d, total, int(budget), L_S)
            self.n_decisions += 1
            if plan:
                self.n_rewrites += 1
                self.n_changes += len(plan)
                self.pred_D_sum += float(info.get("D") or 0.0)
                if info.get("forced") or info.get("kind") == "infeasible_min_cost":
                    self.n_forced += 1
            else:
                self.n_noop += 1
            for i, (rep, _c) in plan.items():
                it = ents[i]
                p = it.path
                if it.rep == "img":
                    self._held.discard(p)
                    evicted += 1
                if rep == "placeholder":
                    if it.rep in ("thumb_text", "text"):
                        self.n_text_dropped += 1
                        mem = self._summaries.get(it.seg.id) if it.seg is not None else None
                        if mem is not None:
                            text_gone.append(mem.id)
                    self._as_text.discard(p)
                    self._level.pop(p, None)
                    self._dropped.add(p)
                else:
                    below = [r for r, _cc in it.rungs if r != "placeholder"]
                    self._as_text.add(p)
                    self._level[p] = below.index(rep)
                    if rep == "thumb_text":
                        self.n_thumb_rungs += 1
                    if it.rep != "img":
                        self.n_downgraded += 1
            kept = {key for key, _t in items if path_of[key] in self._held}
            self.search_s += time.perf_counter() - t0
            self.last_decision = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}
            self.last_decision["n_changes"] = len(plan)
        if text_gone:
            self.record_op("evict", text_gone, reason=f"hist_learned/{self.controller}: planned drop to placeholder")
        return kept, evicted

    def store_state(self):
        out = super().store_state() or {}
        out.update({"controller": self.controller, "scorer": self.scorer, "lambda0": self.lam0, "lambda": self.lam, "K": self.K,
                    "boundaries": self.boundaries, "beam": self.beam, "cost_bin": self.cost_bin, "compact_frac": self.compact_frac,
                    "residual": self.residual, "prefill_term": self.prefill_term, "always_rewrite": self.always_rewrite,
                    "out_tokens": self.o_load, "n_decisions": self.n_decisions, "n_noop": self.n_noop, "n_rewrites": self.n_rewrites,
                    "n_forced": self.n_forced, "n_infeasible": self.n_infeasible, "n_search_fail": self.n_search_fail,
                    "n_finalists": self.n_finalists, "n_changes": self.n_changes, "n_thumb_rungs": self.n_thumb_rungs,
                    "n_ledger_commits": self.n_ledger_commits, "search_s": round(self.search_s, 4),
                    "pred_D_sum": round(self.pred_D_sum, 4), "last_decision": self.last_decision,
                    "native_only": self.native_only, "rehearse": self.rehearse, "has_predictor": self.pred is not None,
                    "typical_d": self.typical_d, "compact": self.compact})
        if self.compact == "pool":
            out.update({"pool_scale": self.pool_scale, "n_markers": sum(1 for v in self._thumbs.values() if v is not None),
                        "n_embeds_sent": self.n_embeds_sent, "n_full_embeds_sent": self.n_full_embeds_sent,
                        "n_transformed_calls": self.n_transformed_calls, "transform_s": round(self.transform_s, 2)})
            if self._marker_info:
                try:
                    out["features"] = self._provider().stats()
                except Exception as e:   # provider not loadable here (no GPU): report, do not fail the run
                    out["features"] = {"error": repr(e)[:200]}
        if self.rehearse:
            out.update({"n_rehearsals": self.n_rehearsals, "n_rehearsal_reject": self.n_rehearsal_reject,
                        "n_rehearsal_fail": self.n_rehearsal_fail, "n_rehearsal_slots": self.n_rehearsal_slots,
                        "rehearse_s": round(self.rehearse_s, 3), "rehearse_prompt_tokens": self.rehearse_prompt_tokens})
        return out
