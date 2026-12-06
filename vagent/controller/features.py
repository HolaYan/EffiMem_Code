"""Planning-time features of one candidate replacement (v11, 2026-10-29).

A candidate is "history slot i goes from its current rendering `rep_from` to `rep_to`" at one agent call. The
feature vector is built from what the controller can see when it plans (paper §3.4: the task, the observations
available through t, source-image/text features, candidate/cost, the current assignment, past action / revisit
signals); nothing from later steps or from the gold output. The same function serves the trainer (rows of
vagent.labels.generate plus the reference run's slot list) and the live policy (segments of the running episode),
so the two cannot drift apart.

    MoveContext   per call: benchmark, number of slots / observation groups, prompt length, the current page
    SlotInfo      per slot: position, source (GUI screen / document page / crop), costs of its renderings,
                  how often the same page appears before / after it, near-duplicate of the next screen
    features(ctx, slot, rep_from, rep_to, cost_from, cost_to, frac_compressed, top_is_img) -> list[float]
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

BENCHES = ("androtmem", "mmlongbench_doc", "longdocurl", "xldocbench")
REP_FROM = ("img", "img_text", "thumb_text", "text")
REP_TO = ("thumb_text", "text", "placeholder")
_BENCH_ALIAS = {"atm": "androtmem", "mmlb": "mmlongbench_doc", "doc": "mmlongbench_doc"}


def bench_name(name: str) -> str:
    name = (name or "").lower()
    return _BENCH_ALIAS.get(name, name)


@dataclass
class MoveContext:
    bench: str                      # one of BENCHES (aliases accepted)
    n_slots: int                    # history slots (images) at this call
    n_groups: int                   # image-bearing messages including the current observation
    prompt_tokens: float            # prompt length (reference run: recorded; live: the controller's estimate)
    current_pages: set = field(default_factory=set)   # (doc_id, page) of the current observation (documents)


@dataclass
class SlotInfo:
    index: int                      # position among history slots, oldest first
    group: int                      # its observation group (0 = oldest image-bearing message)
    is_doc: bool
    is_crop: bool
    page: tuple | None              # (doc_id, page) for document pages / crops, None for GUI screens
    img_tokens: int
    text_tokens: int                # 0 when the slot has no source text
    revisit_before: int = 0         # earlier slots showing the same page
    revisit_after: int = 0          # later slots showing the same page
    near_dup_next: bool = False     # GUI: the next history screen is a near duplicate (phash <= 4)
    cov_task: float = 0.0           # share of the task's words that occur in the slot's source text
    jacc_last: float = 0.0          # Jaccard overlap of the slot's text with the agent's latest message / tool call


FEATURE_NAMES: list[str] = (
    [f"bench_{b}" for b in BENCHES]
    + ["log_n_slots", "log_n_groups", "prompt_k", "rel_pos", "log_age", "is_doc", "is_crop", "has_text",
       "img_k", "text_k", "text_ratio", "revisit_before", "revisit_after", "near_dup_next", "same_page_as_current",
       "cov_task", "jacc_last", "frac_compressed", "top_is_img"]
    + [f"from_{r}" for r in REP_FROM] + [f"to_{r}" for r in REP_TO]
    + ["cost_from_k", "cost_to_k", "dcost_k", "frac_removed"]
)
N_FEATURES = len(FEATURE_NAMES)


def features(ctx: MoveContext, slot: SlotInfo, rep_from: str, rep_to: str, cost_from: float, cost_to: float,
             frac_compressed: float, top_is_img: bool) -> list[float]:
    b = bench_name(ctx.bench)
    n_groups = max(int(ctx.n_groups), 1)
    x = [1.0 if b == name else 0.0 for name in BENCHES]
    x += [math.log1p(max(ctx.n_slots, 0)), math.log1p(n_groups), float(ctx.prompt_tokens) / 1e4,
          (slot.group + 1) / n_groups, math.log1p(max(n_groups - 1 - slot.group, 0)),
          1.0 if slot.is_doc else 0.0, 1.0 if slot.is_crop else 0.0, 1.0 if slot.text_tokens > 0 else 0.0,
          slot.img_tokens / 1e3, slot.text_tokens / 1e3,
          (slot.text_tokens / slot.img_tokens) if slot.img_tokens > 0 else 0.0,
          min(slot.revisit_before, 3) / 3.0, min(slot.revisit_after, 3) / 3.0,
          1.0 if slot.near_dup_next else 0.0,
          1.0 if (slot.page is not None and slot.page in ctx.current_pages) else 0.0,
          float(slot.cov_task), float(slot.jacc_last),
          float(frac_compressed), 1.0 if top_is_img else 0.0]
    x += [1.0 if rep_from == r else 0.0 for r in REP_FROM]
    x += [1.0 if rep_to == r else 0.0 for r in REP_TO]
    cf, ct = float(cost_from), float(cost_to)
    x += [cf / 1e3, ct / 1e3, (cf - ct) / 1e3, (1.0 - ct / cf) if cf > 0 else 0.0]
    assert len(x) == N_FEATURES
    return x


_WORD = re.compile(r"[a-z0-9\u4e00-\u9fff]+")


def words(text: str) -> set:
    return set(_WORD.findall((text or "").lower()))


def overlap(slot_words: set, task_words: set, last_words: set) -> tuple[float, float]:
    """(cov_task, jacc_last) of one slot's words."""
    cov = (len(slot_words & task_words) / len(task_words)) if task_words else 0.0
    jac = (len(slot_words & last_words) / len(slot_words | last_words)) if (slot_words and last_words) else 0.0
    return cov, jac


def slot_infos(slots: list[dict]) -> list[SlotInfo]:
    """SlotInfo for every history slot of one call. `slots` (oldest first): dicts with group, is_doc, is_crop,
    page ((doc_id, page) or None), img_tokens, text_tokens and optional near_dup_next."""
    out = []
    pages = [s.get("page") for s in slots]
    for i, s in enumerate(slots):
        pg = pages[i]
        before = sum(1 for p in pages[:i] if pg is not None and p == pg)
        after = sum(1 for p in pages[i + 1:] if pg is not None and p == pg)
        out.append(SlotInfo(index=i, group=int(s["group"]), is_doc=bool(s.get("is_doc")), is_crop=bool(s.get("is_crop")),
                            page=pg, img_tokens=int(s.get("img_tokens") or 0), text_tokens=int(s.get("text_tokens") or 0),
                            revisit_before=before, revisit_after=after, near_dup_next=bool(s.get("near_dup_next")),
                            cov_task=float(s.get("cov_task") or 0.0), jacc_last=float(s.get("jacc_last") or 0.0)))
    return out


def residual_features(single_preds: list[float], changes: list[tuple[int, float, float]], n_slots: int, n_groups: int) -> list[float]:
    """Features of a multi-slot plan for the interaction residual J_omega: the single predictions it sums and the
    plan's shape. `changes` = [(slot index, cost_from, cost_to)]."""
    k = max(len(changes), 1)
    s = sum(single_preds)
    removed = [((cf - ct) / cf) if cf > 0 else 0.0 for _i, cf, ct in changes]
    first = min((i for i, _cf, _ct in changes), default=0)
    return [math.log1p(k), s, max(single_preds, default=0.0), min(single_preds, default=0.0),
            sum(removed) / k, (first + 1) / max(n_slots, 1), math.log1p(n_slots), math.log1p(n_groups)]


N_RESIDUAL_FEATURES = 8
