"""HistoryCadocPolicy (2026-10-31): CADOC (arXiv:2609.37012) reproduced as a baseline (the authors' code is not public).

CADOC acts on structured spans only (tool results); it defines no handling of images, so every image stays exactly as
in full history, and dialogue, reasoning and actions stay visible. Following the paper:

  object      a tool result whose text is longer than its Card (search hits, document info, ...). Its Card is
              rule-written, no LLM synopsis: <OBJECT_CARD>{"object_ref": "object://obj_<hex>@v1", "origin": {"tool":
              ...}, "type": ..., "version": 1, "contains": {...}}</OBJECT_CARD>; the exact text stays in working memory
              and the agent can call retrieve_object(object_ref, reason), whose result is a new tool result.
  hot tail    the newest blocks (one model response + its tool results) stay raw: at most h blocks and T_hot tokens
  pending     objects that left the hot tail stay raw until a commit replaces ALL pending objects by their Cards
  ledger      per request carrying pending objects raw: commit iff W + w_r G >= Q, else W += w_r G   (Eq. 11-14)
              G = L_keep - L_commit (tokens saved by committing every pending object now)
              Q = F_0 + (1 - w_r) H_shared, H_shared = tokens after the newest pending block up to the cache frontier
              (the previous prompt is taken as fully prefix-cached, so the frontier is the end of the history)
              W resets after a commit
  guards      commit early when pending spans more than 2h blocks or more than 25,600 raw tokens
  defaults    w_r 0.1, h 8 (the paper's replay setting), T_hot 12,800, F_0 0; tokens counted with the reader's
              tokenizer (the paper uses o200k_base for its API backbone)
"""
from __future__ import annotations

import hashlib
import json
import threading
import time

from vagent.core.types import Observation, ToolSpec
from vagent.memory.history_images import HistoryImagesPolicy

RETRIEVE_SCHEMA = {"type": "object", "properties": {"object_ref": {"type": "string"}, "reason": {"type": "string"}},
                   "required": ["object_ref"], "additionalProperties": False}


def blocks(events) -> tuple[dict[int, int], int]:
    """event index -> block, number of blocks. A block = one model response (a contiguous run of ActionEvents) and
    the tool results that follow it, up to the next response."""
    block_of, nb, prev_action = {}, 0, False
    for i, ev in enumerate(events):
        name = type(ev).__name__
        if name == "ActionEvent":
            if not prev_action:
                nb += 1
            block_of[i] = nb - 1
            prev_action = True
        else:
            prev_action = False
            if nb and name in ("ObservationEvent", "AgentErrorEvent", "UserRejectObservation"):
                block_of[i] = nb - 1
    return block_of, nb


def commit_rule(W: float, G: float, Q: float, w_r: float, forced: bool = False) -> bool:
    """CADOC's online rule (Eq. 14): commit every pending replacement iff W + w_r G >= Q (or a guard fires)."""
    return bool(forced or W + w_r * G >= Q)


class HistoryCadocPolicy(HistoryImagesPolicy):
    name = "hist_cadoc"

    def __init__(self, env=None, w_r: float = 0.1, h: int = 8, t_hot: int = 12800, f0: float = 0.0,
                 guard_tokens: int = 25600, text_tokenizer: str = "Qwen/Qwen3-VL-8B-Instruct", **cfg):
        for k in ("keep_last", "old", "select", "rewrite", "links", "recall", "fill", "budget", "text_in_budget"):
            if k in cfg:
                raise ValueError(f"hist_cadoc does not take {k}")
        super().__init__(env=env, **cfg)
        self.w_r, self.h, self.t_hot, self.f0, self.guard_tokens = float(w_r), int(h), int(t_hot), float(f0), int(guard_tokens)
        self.text_tokenizer = text_tokenizer
        self._clock = threading.Lock()
        self.objects: dict[str, dict] = {}      # event id -> {ref, tool, text, card, tok, card_tok}
        self.by_ref: dict[str, str] = {}
        self.committed: set[str] = set()
        self.W = 0.0
        self.n_commits = self.n_forced_commits = self.n_retrievals = self.n_requests_pending = 0
        self.committed_tokens_saved = 0

    # ---- tokens ------------------------------------------------------------------------------------
    _tok = {}

    def _n(self, text: str) -> int:
        if not text:
            return 0
        tok = HistoryCadocPolicy._tok.get(self.text_tokenizer)
        if tok is None:
            from transformers import AutoTokenizer
            tok = HistoryCadocPolicy._tok.setdefault(self.text_tokenizer,
                                                     AutoTokenizer.from_pretrained(self.text_tokenizer, trust_remote_code=True))
        return len(tok(text, add_special_tokens=False).input_ids)

    def _event_tokens(self, ev) -> int:
        from openhands.sdk import ImageContent, TextContent
        content, _ = self._content_of(ev)
        n = 0
        for c in content or []:
            if isinstance(c, TextContent):
                n += self._n(c.text)
            elif isinstance(c, ImageContent):
                from vagent.memory.history_images import _url_path
                n += sum(self._img_tokens(_url_path(u)) for u in c.image_urls)
        if content is None and type(ev).__name__ == "ActionEvent":   # a model response: its thought + tool call
            act = getattr(ev, "action", None)
            args = act.model_dump(mode="json") if act is not None and hasattr(act, "model_dump") else {}
            n += self._n(str(getattr(ev, "thought", "") or "")) + self._n(json.dumps(args, ensure_ascii=False))
        return n

    # ---- objects and Cards ---------------------------------------------------------------------------
    def _card(self, ev_id: str, tool: str, text: str) -> tuple[str, str]:
        ref = f"object://obj_{hashlib.sha1((self.env.episode_id + ev_id).encode()).hexdigest()[:12]}@v1"
        lines = text.splitlines()
        try:
            obj = json.loads(text)
            kind = "json"
            contains = {"top_level_keys": sorted(obj)[:20]} if isinstance(obj, dict) else {"n_items": len(obj)} \
                if isinstance(obj, list) else {}
        except Exception:
            kind = "text"
            contains = {"n_lines": len(lines), "n_chars": len(text)}
        card = {"object_ref": ref, "origin": {"tool": tool}, "type": kind, "version": 1, "contains": contains}
        return ref, "<OBJECT_CARD>" + json.dumps(card, ensure_ascii=False) + "</OBJECT_CARD>"

    def _object_of(self, ev):
        """The registered object for a tool-result event (created on first sight), or None if it is not one."""
        from openhands.sdk import TextContent
        if type(ev).__name__ != "ObservationEvent":
            return None
        eid = str(ev.id)
        with self._clock:
            if eid in self.objects:
                return self.objects[eid]
        content, _ = self._content_of(ev)
        text = "\n".join(c.text for c in content or [] if isinstance(c, TextContent))
        if not text.strip():
            return None
        ref, card = self._card(eid, ev.tool_name, text)
        o = {"ref": ref, "tool": ev.tool_name, "text": text, "card": card, "tok": self._n(text), "card_tok": self._n(card)}
        if o["tok"] <= o["card_tok"]:
            o = None                      # shorter than its Card: not a structured span worth carding
        if o is not None:   # registered, so the ledger counts a shown Card as injected memory
            from vagent.core.types import Kind, Segment
            seg = Segment(id=f"{self.env.episode_id}/card/{ref.rsplit('_', 1)[1]}", kind=Kind.MEMORY,
                          step=getattr(self.env, "step_idx", 0), text=card, meta={"card_of": eid})
            self.env.registry.register(seg)
            o["card_id"] = seg.id
            with self.env.registry._lock:   # the tool result's own text segment(s)
                o["text_ids"] = [e.seg.id for e in self.env.registry.texts
                                 if e.seg.meta.get("tool_result") and e.seg.text and e.seg.text in text]
        with self._clock:
            self.objects[eid] = o
            if o is not None:
                self.by_ref[ref] = eid
        return o

    # ---- the decision -------------------------------------------------------------------------------
    def filter_view(self, view):
        from openhands.sdk import TextContent
        t0 = time.perf_counter()
        events = list(view.events)
        block_of, nb = blocks(events)
        if nb == 0:
            return self._finish(view, events)
        # hot tail: newest blocks, at most h of them and T_hot tokens
        btok = [0] * nb
        for i, b in block_of.items():
            if b >= 0:
                btok[b] += self._event_tokens(events[i])
        hot, acc = set(), 0
        for b in range(nb - 1, -1, -1):
            if len(hot) >= self.h or acc + btok[b] > self.t_hot:
                break
            hot.add(b)
            acc += btok[b]
        pending = []   # (event index, object) raw objects outside the hot tail
        for i, b in block_of.items():
            if b in hot or b < 0:
                continue
            o = self._object_of(events[i])
            if o is not None and str(events[i].id) not in self.committed:
                pending.append((i, b, o))
        if pending:
            G = sum(o["tok"] - o["card_tok"] for _i, _b, o in pending)
            newest = max(i for i, _b, _o in pending)
            h_shared = sum(self._event_tokens(events[j]) for j in range(newest + 1, len(events)))
            Q = self.f0 + (1.0 - self.w_r) * h_shared
            blocks_pending = len({b for _i, b, _o in pending})
            raw = sum(o["tok"] for _i, _b, o in pending)
            forced = blocks_pending > 2 * self.h or raw > self.guard_tokens
            if commit_rule(self.W, G, Q, self.w_r, forced):
                with self._clock:
                    for i, _b, o in pending:
                        self.committed.add(str(events[i].id))
                    self.committed_tokens_saved += G
                self.n_commits += 1
                self.n_forced_commits += int(forced)
                self.W = 0.0
                self.record_op("compress", [], reason=f"CADOC commit of {len(pending)} objects (G={G}, Q={Q:.0f}, forced={forced})")
            else:
                self.W += self.w_r * G
                self.n_requests_pending += 1
        new_events = list(events)
        changed = False
        for i, ev in enumerate(events):
            if type(ev).__name__ != "ObservationEvent" or str(ev.id) not in self.committed:
                continue
            o = self.objects.get(str(ev.id))
            content, kind = self._content_of(ev)
            out, done = [], False
            for c in content:
                if isinstance(c, TextContent):
                    if not done:
                        out.append(TextContent(text=o["card"]))
                        done = True
                else:
                    out.append(c)     # images inside a tool result stay as in full history
            new_events[i] = self._with_content(ev, kind, out)
            changed = True
        self.alloc_s += time.perf_counter() - t0
        self.n_alloc += 1
        if not changed:
            return self._finish(view, events)
        return self._finish(view.model_copy(update={"events": new_events}), new_events)

    def expected_contents(self) -> set[str] | None:
        exp = super().expected_contents()
        if exp is None:
            return None
        with self._clock:
            objs = [(eid, o) for eid, o in self.objects.items() if o is not None]
            committed = set(self.committed)
        for eid, o in objs:
            if eid in committed:
                exp -= set(o.get("text_ids", []))
            else:
                exp.discard(o.get("card_id"))
        return exp

    # ---- retrieval tool -----------------------------------------------------------------------------
    def tools(self) -> list:
        return [ToolSpec("retrieve_object", "Return the exact content of an earlier tool result that is shown as an "
                         "<OBJECT_CARD>; pass its object_ref.", RETRIEVE_SCHEMA, self._t_retrieve)]

    def _t_retrieve(self, args) -> Observation:
        env = self.env
        eid = self.by_ref.get(str(args.get("object_ref", "")).strip())
        if eid is None:
            return env.error_obs(f"Unknown object_ref {args.get('object_ref')!r}.")
        self.n_retrievals += 1
        return Observation(segments=[env.text_seg(self.objects[eid]["text"], tool_result=True)])

    def store_state(self):
        out = super().store_state() or {}
        n_obj = sum(1 for o in self.objects.values() if o is not None)
        out.update({"cadoc_w_r": self.w_r, "cadoc_h": self.h, "cadoc_t_hot": self.t_hot, "n_objects": n_obj,
                    "n_committed": len(self.committed), "n_commits": self.n_commits,
                    "n_forced_commits": self.n_forced_commits, "n_retrievals": self.n_retrievals,
                    "n_requests_pending": self.n_requests_pending, "ledger_W": self.W,
                    "committed_tokens_saved": self.committed_tokens_saved, "alloc_s": self.alloc_s, "n_alloc": self.n_alloc})
        return out
