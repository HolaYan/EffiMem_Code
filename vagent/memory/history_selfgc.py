"""HistorySelfGCPolicy (2026-10-31): Self-GC (arXiv:2607.00692) reproduced as a baseline from its published contract
(no code release; the planner prompt itself is not published, its rules are; the prompt below states them).

Self-GC edits text objects only and defines no handling of images, so every image stays exactly as in full history.
Objects: `function:<tool>:<n>` = the n-th result of <tool> (assistant turns are not GC targets; the single user request
is the active instruction and stays). Following the paper:

  trigger     at a turn boundary, when the GC-eligible tokens (tool results outside the latest turn) reach
              `pressure` (0.3, the paper's "30% compression threshold") of the active view, and new objects appeared
              since the last plan
  planner     a side-channel call on a forked prefix: the agent's last prompt with every tool result tagged
              <turn id="function:<tool>:<n>"/> plus the planner instruction; the planner is the reader itself (usage
              `condenser`, billed separately); output <above_conversation_summary>...</...><gc_plan><fold|mask|prune
              kind="function" reason="...">tool:n</...></gc_plan>
  rehearsal   harness-side: drop invalid targets and edits to the latest turn, one action per object (prune > fold >
              mask), project the edited view and its savings
  commit      immediately when the projected pruning of the active view exceeds `commit_cut` (0.3); otherwise the
              plan stays pending until cache expiry or the next task boundary, which a single-task episode served
              with a persistent prefix cache never reaches, so it is not applied
  edits       fold: payload to a sidecar, a compact recovery pointer in place, a reminder on the user request;
              mask: head and tail kept (2 lines / 200 characters each), the middle elided; prune: removed
Decisions the paper leaves open (stated in the comparator table): the planner wording, the planner model (the
reader), the trigger reading of the 30% threshold, the mask lengths, and no recovery tool (the paper defines none).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from vagent.memory.history_cadoc import HistoryCadocPolicy

PLANNER_PROMPT = """You are the context garbage collector for the agent whose working context is above. Each tool result \
is tagged <turn id="function:<tool>:<n>"/>. Propose edits that shrink this context without removing anything the \
agent still needs.
Rules:
1. Exclude the latest visible turn, the active task instruction, live handles, editable artifact bodies, and exact \
evidence the agent may still need to quote.
2. Prefer tool-level actions: each edit targets one whole tool result.
3. Use prune only for obsolete low-signal trace, mask for repetitive log-like middle content, and fold for large \
bodies that may be needed later.
4. Reply with XML only: <above_conversation_summary>one or two sentences on the work so far\
</above_conversation_summary><gc_plan>...</gc_plan>, where gc_plan holds elements such as \
<fold kind="function" reason="stable_artifact">search_text:2</fold>, <mask kind="function" reason="repetitive">\
view_pages:1</mask> or <prune kind="function" reason="obsolete">get_doc_info:1</prune>, one target each. \
Return an empty <gc_plan></gc_plan> if nothing should change."""

EDIT_RE = re.compile(r"<(fold|mask|prune)\b[^>]*>\s*([^<]+?)\s*</\1>", re.S)
RANK = {"prune": 3, "fold": 2, "mask": 1}


def parse_plan(text: str) -> list[tuple[str, str]]:
    """[(action, 'tool:n')] from the planner's XML (only inside <gc_plan> when present)."""
    m = re.search(r"<gc_plan>(.*?)</gc_plan>", text or "", re.S)
    body = m.group(1) if m else (text or "")
    return [(a, t.strip()) for a, t in EDIT_RE.findall(body)]


def mask_text(text: str, lines: int = 2, chars: int = 200) -> str:
    ls = text.splitlines()
    if len(ls) > 2 * lines + 1:
        return "\n".join(ls[:lines] + [f"[... masked: {len(ls) - 2 * lines} lines elided ...]"] + ls[-lines:])
    if len(text) > 2 * chars + 40:
        return text[:chars] + f" [... masked: {len(text) - 2 * chars} characters elided ...] " + text[-chars:]
    return text


class HistorySelfGCPolicy(HistoryCadocPolicy):
    name = "hist_selfgc"
    aux_usage = "condenser"

    def __init__(self, env=None, pressure: float = 0.3, commit_cut: float = 0.3, planner_max_tokens: int = 512, **cfg):
        for k in ("w_r", "h", "t_hot", "f0", "guard_tokens"):
            if k in cfg:
                raise ValueError(f"hist_selfgc does not take {k}")
        super().__init__(env=env, **cfg)
        self.pressure, self.commit_cut, self.planner_max_tokens = float(pressure), float(commit_cut), int(planner_max_tokens)
        self.edits: dict[str, tuple[str, str]] = {}     # event id -> (action, new text), committed
        self.pending_plans = 0
        self.n_plans = self.n_plan_fail = self.n_gc_commits = self.n_edits_dropped = 0
        self._planned_n_objects = 0
        self.plan_s = 0.0
        self.episode_ctx = None
        self.aux_llm = None
        self._sidecar = None

    @property
    def needs_aux_llm(self) -> bool:
        return True

    def tools(self) -> list:
        return []      # Self-GC defines no recovery tool

    # ---- objects ------------------------------------------------------------------------------------
    def _objects(self, events) -> list[tuple[int, str, str]]:
        """[(event index, 'tool:n', text)] for every tool result with text, in order."""
        from openhands.sdk import TextContent
        out, count = [], {}
        for i, ev in enumerate(events):
            if type(ev).__name__ != "ObservationEvent":
                continue
            count[ev.tool_name] = count.get(ev.tool_name, 0) + 1
            content, _ = self._content_of(ev)
            text = "\n".join(c.text for c in content or [] if isinstance(c, TextContent))
            if text.strip():
                out.append((i, f"{ev.tool_name}:{count[ev.tool_name]}", text))
        return out

    def _plan(self, tags: dict[int, str]) -> str | None:
        """The planner's reply on the forked prefix (the agent's last prompt, tool results tagged)."""
        import httpx
        ctx = self.episode_ctx
        last = getattr(ctx, "last_agent", None) if ctx is not None else None
        if not last or self.aux_llm is None:
            return None
        msgs = json.loads(json.dumps(last["messages"]))
        k = 0
        ordered = [tags[i] for i in sorted(tags)]
        for m in msgs:
            if m.get("role") == "tool":
                if k < len(ordered):
                    tag = f'<turn id="function:{ordered[k]}"/>\n'
                    if isinstance(m.get("content"), list):
                        m["content"] = [{"type": "text", "text": tag}] + m["content"]
                    else:
                        m["content"] = tag + (m.get("content") or "")
                k += 1
        msgs.append({"role": "user", "content": PLANNER_PROMPT})
        base, model = self.aux_llm
        t0 = time.time()
        self.n_plans += 1
        try:
            r = httpx.post(base.rstrip("/") + "/chat/completions",
                           json={"model": model, "messages": msgs, "max_tokens": self.planner_max_tokens}, timeout=900)
            r.raise_for_status()
            return r.json()["choices"][0]["message"].get("content") or ""
        except Exception:
            self.n_plan_fail += 1
            return None
        finally:
            self.plan_s += time.time() - t0

    def _apply(self, action: str, eid: str, oid: str, text: str) -> str:
        if action == "prune":
            return f"[pruned function:{oid}]"
        if action == "mask":
            return mask_text(text)
        if self._sidecar is None:
            self._sidecar = Path(getattr(self.env, "media_dir", ".")) / "gc_sidecar"
            self._sidecar.mkdir(parents=True, exist_ok=True)
        f = self._sidecar / f"{oid.replace(':', '_')}.txt"
        f.write_text(text)
        return f"[folded function:{oid}: the exact payload is in the sidecar {f.name}]"

    # ---- the decision -------------------------------------------------------------------------------
    def filter_view(self, view):
        from openhands.sdk import TextContent
        t0 = time.perf_counter()
        events = list(view.events)
        objs = self._objects(events)
        from vagent.memory.history_cadoc import blocks
        block_of, nb = blocks(events)
        latest = {i for i, b in block_of.items() if b == nb - 1 and type(events[i]).__name__ == "ObservationEvent"}
        eligible = [(i, oid, t) for i, oid, t in objs if i not in latest and str(events[i].id) not in self.edits]
        view_tok = sum(self._event_tokens(ev) for ev in events)
        elig_tok = sum(self._n(t) for _i, _o, t in eligible)
        if eligible and view_tok and elig_tok >= self.pressure * view_tok and len(objs) > self._planned_n_objects:
            self._planned_n_objects = len(objs)
            reply = self._plan({i: oid for i, oid, _t in objs})
            if reply is not None:
                by_oid = {oid: (i, t) for i, oid, t in eligible}
                chosen: dict[str, str] = {}
                for action, target in parse_plan(reply):
                    target = target.split("function:", 1)[-1]
                    if target not in by_oid:
                        self.n_edits_dropped += 1      # invalid id, the latest turn, or already edited
                        continue
                    if RANK[action] > RANK.get(chosen.get(target, ""), 0):
                        chosen[target] = action
                new = {oid: self._apply(a, str(events[by_oid[oid][0]].id), oid, by_oid[oid][1]) for oid, a in chosen.items()}
                saved = sum(self._n(by_oid[oid][1]) - self._n(txt) for oid, txt in new.items())
                if new and saved > self.commit_cut * view_tok:
                    for oid, txt in new.items():
                        self.edits[str(events[by_oid[oid][0]].id)] = (chosen[oid], txt, oid)
                    self.n_gc_commits += 1
                    self.record_op("compress", [], reason=f"Self-GC commit: {len(new)} edits, {saved} tokens")
                elif new:
                    self.pending_plans += 1       # below the commit cut: pending until a task boundary
        new_events, changed, folded = list(events), False, []
        for i, ev in enumerate(events):
            e = self.edits.get(str(ev.id)) if type(ev).__name__ == "ObservationEvent" else None
            if e is None:
                continue
            content, kind = self._content_of(ev)
            out, done = [], False
            for c in content:
                if isinstance(c, TextContent):
                    if not done:
                        out.append(TextContent(text=e[1]))
                        done = True
                else:
                    out.append(c)        # images stay as in full history
            new_events[i] = self._with_content(ev, kind, out)
            changed = True
            if e[0] == "fold":
                folded.append(e[2])
        if folded:   # the control-plane reminder on the user request
            for i, ev in enumerate(new_events):
                content, kind = self._content_of(ev)
                if type(ev).__name__ == "MessageEvent" and getattr(ev, "source", "") == "user" and content:
                    note = "[Self-GC reminder: folded tool results " + ", ".join(f"function:{o}" for o in folded) + \
                           "; their exact payloads are kept in sidecar files]"
                    new_events[i] = self._with_content(ev, kind, list(content) + [TextContent(text=note)])
                    break
        self.alloc_s += time.perf_counter() - t0
        self.n_alloc += 1
        if not changed:
            return self._finish(view, events)
        return self._finish(view.model_copy(update={"events": new_events}), new_events)

    def expected_contents(self) -> set[str] | None:
        """Edited tool results and the reminder are not registered segments: no expected-set check once a plan is
        committed; before that the prompt is the full-history prompt."""
        from vagent.memory.history_images import HistoryImagesPolicy
        return None if self.edits else HistoryImagesPolicy.expected_contents(self)

    def store_state(self):
        out = HistoryCadocPolicy.__mro__[1].store_state(self) or {}
        out.update({"selfgc_pressure": self.pressure, "selfgc_commit_cut": self.commit_cut, "n_plans": self.n_plans,
                    "n_plan_fail": self.n_plan_fail, "n_gc_commits": self.n_gc_commits, "n_edits": len(self.edits),
                    "n_edits_dropped": self.n_edits_dropped, "pending_plans": self.pending_plans,
                    "plan_s": round(self.plan_s, 2), "alloc_s": self.alloc_s, "n_alloc": self.n_alloc})
        return out
