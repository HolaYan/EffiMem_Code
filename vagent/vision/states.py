"""Fixed offline allocator for compression states (v9, 2026-10-27; "allocator_v1").

Deployment rule it mirrors (InPlace, rewrite: batched, text_in_budget): history items are images with their
source text; when the held history exceeds the budget B, one batch walks the items oldest first and moves each one
level down the ladder full -> pool2 -> pool4 -> text -> placeholder until the total is at low_water x B (items
without text skip the text level). Between batches new observations are appended at full fidelity. For training
(C) a state is drawn by choosing the budget from `budgets`, the batch time u (the batch saw the first u history
items; later ones are still full) and, with probability p_full, no compression at all. The same function with a
fixed seed gives the frozen states of the six-cell evaluation (exported with the sample). No learned component,
no gradient: a protocol, not a loss.
"""
from __future__ import annotations

import math
import random

from vagent.vision.pooling import LEVELS, SCALE, VISUAL_LEVELS

BUDGETS = (4000, 8000, 16000)


def level_cost(level: str, img_tokens: int, hw: tuple[int, int] | None, text_tokens: int, placeholder_tokens: int,
               level_tokens: dict | None = None) -> int:
    """Native tokens of one history item at `level`; hw = merged (h2, w2) for exact pooled counts (else /s^2);
    `level_tokens` = exact visual counts per level of another reader family (vagent.vision.families)."""
    if level == "placeholder":
        return placeholder_tokens
    if level == "text":
        return text_tokens if text_tokens else placeholder_tokens
    if level_tokens and level in level_tokens:
        return int(level_tokens[level]) + text_tokens
    s = SCALE[level]
    if hw is not None:
        vis = max(1, math.ceil(hw[0] / s)) * max(1, math.ceil(hw[1] / s))
    else:
        vis = max(1, math.ceil(img_tokens / (s * s)))
    return vis + text_tokens


def ladder(has_text: bool) -> list[str]:
    return [l for l in LEVELS if has_text or l != "text"]


def allocate_v1(items: list[dict], budget: int, low_water: float = 0.5, u: int | None = None) -> list[str]:
    """items (oldest first): {"img_tokens", "hw", "text_tokens", "placeholder_tokens"}. Returns a level per item.
    u: the batch saw only the first u items (default all). One batch = repeated oldest-first sweeps, each moving
    an item one level down, until the held total <= low_water * budget or nothing can move."""
    n = len(items)
    u = n if u is None else max(0, min(u, n))
    levels = ["full"] * n
    cost = lambda i: level_cost(levels[i], items[i]["img_tokens"], items[i].get("hw"), items[i].get("text_tokens", 0),
                                items[i].get("placeholder_tokens", 12), items[i].get("level_tokens"))
    total = sum(cost(i) for i in range(u))
    if total <= budget:
        return levels
    target = low_water * budget
    while total > target:
        moved = False
        for i in range(u):
            lad = ladder(bool(items[i].get("text_tokens")))
            k = lad.index(levels[i])
            if k + 1 < len(lad):
                before = cost(i)
                levels[i] = lad[k + 1]
                total += cost(i) - before
                moved = True
                if total <= target:
                    break
        if not moved:
            break
    return levels


def sample_state(items: list[dict], rng: random.Random, budgets=BUDGETS, p_full: float = 0.25,
                 low_water: float = 0.5) -> dict:
    """A training state: {"levels", "budget", "u", "kind"}; kind full | mixed."""
    n = len(items)
    if n == 0 or rng.random() < p_full:
        return {"levels": ["full"] * n, "budget": None, "u": n, "kind": "full"}
    b = rng.choice(list(budgets))
    u = rng.randint(max(1, n // 2), n)
    return {"levels": allocate_v1(items, b, low_water, u), "budget": b, "u": u, "kind": "mixed"}


def eval_state(items: list[dict], budget: int = 8000, low_water: float = 0.5) -> dict:
    """The frozen evaluation state: one batch over the whole history at `budget`."""
    return {"levels": allocate_v1(items, budget, low_water), "budget": budget, "u": len(items), "kind": "eval"}


def summarize(levels: list[str]) -> dict:
    return {l: levels.count(l) for l in LEVELS if l in levels}


def n_visual(levels: list[str]) -> int:
    return sum(l in VISUAL_LEVELS for l in levels)
