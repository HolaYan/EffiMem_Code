"""Per-episode memory log builder: one JSON record per agent call -> memory/<episode>.jsonl.

A record joins three things at the same instant (the moment the request is sent):
  * the policy's memory *state* (`ContextPolicy.snapshot()`: what it intends to put in the prompt),
  * the memory *operations* since the previous call (explicit `record_op()` calls + inferred add/evict),
  * what the request actually contained (the PromptLedger's per-segment token counts).

Nothing here talks to the model; it only reads what the proxy already has. See

Record schema (v = 1)::

    {"v": 1, "episode_id", "call_id", "step", "policy",
     "state": {"n_items", "n_in_prompt", "tokens_in_prompt",
               "items": [{"id", "kind", "step" (origin), "is_image", "meta", "preview"?,
                          "tokens", "category", "expected", "in_prompt"}],   # full mode / keyframes
               "delta"?: {"added": [<item>...], "removed": [id...], "changed": [{"id","expected","in_prompt","tokens"}]},
               "store"?},
     "ops":   [{"op": add|evict|summarize|compress|retrieve, "seg_ids" (consumed), "new_ids" (produced),
                "tokens", "tokens_before", "tokens_after", "reason", "aux_call_ids", "implicit"}],
     "prompt": {"prompt_tokens", "cached_tokens", "computed_prompt_tokens", "by_category": {...}},
     "check":  {"expected_missing": [...], "expected_extra": [...], "flags": "..."}}

`expected` = the policy wanted it in the prompt; `in_prompt` = the ledger found it in the request.
expected && !in_prompt or !expected && in_prompt is a harness/policy disagreement (also flagged in calls.jsonl).
"""
from __future__ import annotations

from typing import Any

from vagent.core.types import Category as C, Kind
from vagent.memory.base import _item

SCHEMA_VERSION = 1


class MemoryLog:
    """mode: "full" writes the whole item list in every record (O(n^2) per episode); "delta" (default) writes
    only items added / removed / changed since the previous record (O(n)), plus a full keyframe every
    `keyframe_every` records so a reader can start mid-episode. `expand_records()` turns either back into full
    per-call states (lossless: an item's category is a function of its kind, origin step and the call's step,
    so `expand_records` recomputes it, mirroring profiling/ledger.py)."""

    def __init__(self, episode_id: str, policy_name: str, mode: str = "delta", keyframe_every: int = 50):
        if mode not in ("full", "delta"):
            raise ValueError(f"memory log mode must be 'full' or 'delta', got {mode!r}")
        self.episode_id = episode_id
        self.policy_name = policy_name
        self.mode = mode
        self.keyframe_every = max(1, int(keyframe_every))
        self._held: dict[str, tuple] = {}      # what a reader holds after the last record: id -> (expected, in_prompt, tokens)
        self._tokens: dict[str, int] = {}      # last known token count per segment id
        self._prev_ids: set[str] | None = None
        self.n_records = 0
        self.n_ops = 0
        self.n_evicted_segments = 0

    # ------------------------------------------------------------------------------------------
    def build(self, *, call_id: str, step: int | None, row: dict, view: dict, led, registry=None) -> dict:
        """`view` is ContextPolicy.memory_view(); `led` the LedgerResult of the same request."""
        state_in = view.get("state") or {}
        items_in = state_in.get("items")
        detail = getattr(led, "seg_detail", {}) or {}
        matched = set(detail)

        items: list[dict] = []
        expected_ids: set[str] = set()
        for it in (items_in or []):
            expected_ids.add(it["id"])
            d = detail.get(it["id"])
            it = dict(it)
            it.update({"tokens": d["tokens"] if d else self._tokens.get(it["id"]),
                       "category": d["category"] if d else None, "expected": True, "in_prompt": d is not None})
            items.append(it)
        if registry is not None:   # in the prompt but not declared by the policy
            for sid in matched - expected_ids:
                seg = registry.by_id.get(sid)
                it = _item(seg) if seg is not None else {"id": sid, "kind": "unregistered", "step": None,
                                                         "is_image": False, "meta": {}}
                it.update({"tokens": detail[sid]["tokens"], "category": detail[sid]["category"],
                           "expected": False, "in_prompt": True})
                items.append(it)

        cur_ids = {it["id"] for it in items if it["expected"]} if items_in is not None else None
        ops = self._ops(view, cur_ids, detail)
        for sid, d in detail.items():   # after _ops: tokens_before must reflect what the previous prompts contained
            self._tokens[sid] = d["tokens"]

        state: dict[str, Any] = {
            "n_items": len(items), "n_in_prompt": sum(1 for it in items if it["in_prompt"]),
            "tokens_in_prompt": sum(it["tokens"] or 0 for it in items if it["in_prompt"]),
            "items": items if items_in is not None else None,
        }
        if items_in is not None:
            cur = {it["id"]: it for it in items}
            if self.mode == "delta" and self.n_records % self.keyframe_every != 0:
                state["items"] = None
                state["delta"] = {
                    "added": [it for i, it in cur.items() if i not in self._held],
                    "removed": [i for i in self._held if i not in cur],
                    "changed": [{"id": i, "expected": it["expected"], "in_prompt": it["in_prompt"], "tokens": it["tokens"]}
                                for i, it in cur.items()
                                if i in self._held and self._held[i] != (it["expected"], it["in_prompt"], it["tokens"])],
                }
            self._held = {i: (it["expected"], it["in_prompt"], it["tokens"]) for i, it in cur.items()}
        if "store" in state_in:
            state["store"] = state_in["store"]

        rec = {
            "v": SCHEMA_VERSION, "episode_id": self.episode_id, "call_id": call_id, "step": step,
            "policy": self.policy_name, "state": state, "ops": ops,
            "prompt": {
                "prompt_tokens": row.get("prompt_tokens"), "cached_tokens": row.get("cached_tokens"),
                "computed_prompt_tokens": row.get("computed_prompt_tokens"),
                "by_category": {k: v for k, v in led.seg_tokens.items() if v},
            },
            "check": {"expected_missing": list(led.expected_missing)[:20], "expected_extra": list(led.expected_extra)[:20],
                      "flags": ",".join(led.flags)},
        }
        self.n_records += 1
        self.n_ops += len(ops)
        return rec

    # ------------------------------------------------------------------------------------------
    def _ops(self, view: dict, cur_ids: set[str] | None, detail: dict) -> list[dict]:
        ops: list[dict] = []
        covered: set[str] = set()
        for op in view.get("explicit_ops") or []:
            op = dict(op)
            ids, new = op.get("seg_ids") or [], op.get("new_ids") or []
            covered.update(ids)
            covered.update(new)
            if op.get("tokens_before") is None and ids:
                known = [self._tokens[i] for i in ids if i in self._tokens]
                op["tokens_before"] = sum(known) if known else None
            if op.get("tokens_after") is None and new:
                got = [detail[i]["tokens"] for i in new if i in detail]
                op["tokens_after"] = sum(got) if got else None
            op["tokens"] = op["tokens_before"] if op["op"] == "evict" else \
                (op["tokens_after"] if op["tokens_after"] is not None else op["tokens_before"])
            ops.append(op)
        if cur_ids is not None:
            prev = self._prev_ids if self._prev_ids is not None else set()
            added = sorted(cur_ids - prev - covered)
            evicted = sorted(prev - cur_ids - covered)
            if added:
                t = sum(detail[i]["tokens"] if i in detail else self._tokens.get(i, 0) for i in added)
                ops.append({"op": "add", "seg_ids": [], "new_ids": added, "tokens": t, "tokens_before": 0,
                            "tokens_after": t, "reason": "emitted", "aux_call_ids": [], "implicit": True})
            if evicted:
                self.n_evicted_segments += len(evicted)
                known = sum(self._tokens.get(i, 0) for i in evicted)
                ops.append({"op": "evict", "seg_ids": evicted, "new_ids": [], "tokens": known, "tokens_before": known,
                            "tokens_after": 0, "reason": view.get("implicit_evict_reason", "not_in_context"),
                            "aux_call_ids": [], "implicit": True})
            self._prev_ids = set(cur_ids)
        return ops

    def summary(self) -> dict:
        return {"n_records": self.n_records, "n_ops": self.n_ops, "n_evicted_segments": self.n_evicted_segments}


def _category(it: dict, current_step) -> str | None:
    """Same rule as PromptLedger (_image_category/_text_category); needed to expand delta logs losslessly."""
    kind = it.get("kind")
    if kind == Kind.TASK:
        return C.TASK_INSTRUCTION
    if kind == Kind.MEMORY:
        return C.MEMORY_INJECTED
    if kind not in (Kind.OBS_IMAGE, Kind.OBS_TEXT):
        return it.get("category")
    cur = it.get("step") == current_step
    if it.get("is_image"):
        return C.OBS_CURRENT_IMAGE if cur else C.HIST_IMAGE
    if cur:
        return C.OBS_CURRENT_TEXT
    return C.HIST_TOOL_RESULT if (it.get("meta") or {}).get("tool_result") else C.HIST_TEXT_OBS


def expand_records(recs: list[dict]) -> list[dict]:
    """Replay delta records into full ones: every returned record has `state.items` (None if the policy declared
    no items). Idempotent on full-mode logs."""
    held: dict[str, dict] = {}
    out: list[dict] = []
    for r in recs:
        st = dict(r["state"])
        delta = st.pop("delta", None)
        if delta is not None:
            for i in delta["removed"]:
                held.pop(i, None)
            for it in delta["added"]:
                held[it["id"]] = dict(it)
            for ch in delta["changed"]:
                held[ch["id"]].update({k: v for k, v in ch.items() if k != "id"})
            st["items"] = []
            for v in held.values():
                v = dict(v)
                if v.get("in_prompt"):
                    v["category"] = _category(v, r.get("step"))
                st["items"].append(v)
        elif st.get("items") is not None:
            held = {it["id"]: dict(it) for it in st["items"]}
        out.append({**r, "state": st})
    return out
