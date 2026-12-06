"""Evaluation conditions -> the visual tokens of every page (docs/compact-visual-memory-method.md §6 "Conditions").

Window pages (last two) are native in every condition; the text of the prompt is identical across conditions.

    full                retired pages: OCR text + native features
    k16                 retired pages: OCR text + k16
    <R>                 retired pages: OCR text + residual module R applied to k16 (R = k16r, k16r-kl, k16r-o, ...)
    full-r              retired pages: OCR text + full-R (the full-R module applied to the native tokens themselves)
    <S>-1               S in bm25 / learned / colqwen / oracle restores its top-1 retired page to native; others k16
    <S>-1+<R>           as <S>-1, the other retired pages use residual module R
                        (e.g. colqwen-1+k16r = the default method, learned-1+k16r-kl = the -KL ablation row)

A residual name R must match a checkpoint passed to the evaluation (--residual NAME=PATH).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from vagent.k16r.pooling import K_GRID

SELECTORS = ("bm25", "learned", "colqwen", "oracle")


@dataclass(frozen=True)
class Condition:
    name: str
    selector: str | None      # None: no restoration
    mem: str                  # "native" | "k16" | residual name | "full-r"


def parse(name: str) -> Condition:
    n = name.strip()
    if n == "full":
        return Condition(n, None, "native")
    if n == "full-r":
        return Condition(n, None, "full-r")
    sel, mem = None, n
    if "-1" in n.split("+")[0] and n.split("+")[0].endswith("-1"):
        head = n.split("+")[0][:-2]
        if head not in SELECTORS:
            raise ValueError(f"unknown selector in condition {name!r}; known {SELECTORS}")
        sel = head
        mem = n.split("+", 1)[1] if "+" in n else "k16"
    return Condition(n, sel, mem)


def page_inputs(cond: Condition, pages: list, mem: dict, restore: int | None = None) -> tuple[list, list, dict]:
    """(per-page features, per-page grids, info) for one question.

    pages: list of reader.Page (native features; retired ones may be offloaded to CPU);
    mem: {"k16": {j: [16, D]}, <residual name>: {j: [16, D]}, "full-r": {j: [n_j, D]}} for the retired pages,
    computed once per deck (`deck_memories`); restore: the retired page the selector chose (ignored without one)."""
    n = len(pages)
    retired = list(range(n - 2))
    feats, grids = [None] * n, [None] * n
    for j in range(n - 2, n):
        feats[j], grids[j] = pages[j].feats, pages[j].grid
    restored = restore if cond.selector is not None else None
    if restored is not None and restored not in retired:
        raise ValueError(f"restored page {restored} is not a retired page (n={n})")
    for j in retired:
        if j == restored or cond.mem == "native":
            feats[j], grids[j] = pages[j].feats, pages[j].grid
        elif cond.mem == "full-r":
            feats[j], grids[j] = mem["full-r"][j], pages[j].grid
        else:
            if cond.mem not in mem:
                raise KeyError(f"condition {cond.name}: no memory {cond.mem!r} (have {list(mem)})")
            feats[j], grids[j] = mem[cond.mem][j], K_GRID
    return feats, grids, {"restored": restored}


@torch.no_grad()
def deck_memories(pages: list, names: set, residuals: dict, device) -> dict:
    """The retired pages' memories a deck needs, computed ONCE when the deck is written (native features are read
    here and nowhere else unless a page is restored): always k16; k16 + residual R for every residual name in
    `names`; full-R if "full-r" is in `names`. Results stay on `device`."""
    from vagent.k16r.pooling import pool_k16
    n = len(pages)
    retired = list(range(n - 2))
    nat = {j: pages[j].feats.to(device) for j in retired}
    out = {"k16": {j: pool_k16(nat[j], pages[j].grid) for j in retired}}
    for name in names:
        if name in ("native", "k16"):
            continue
        mod = residuals[name]
        if name == "full-r":
            outs = mod.pages([nat[j] for j in retired], [nat[j] for j in retired])
        else:
            outs = mod.pages([out["k16"][j] for j in retired], [nat[j] for j in retired])
        out[name] = dict(zip(retired, outs))
    return out


def needs_native_retired(cond: Condition) -> bool:
    """True if the condition reads native features of (non-restored) retired pages at question time."""
    return cond.mem in ("native", "full-r")


