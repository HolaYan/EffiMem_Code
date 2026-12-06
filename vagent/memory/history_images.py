"""HistoryImagesPolicy: controls which *history images* the OpenHands agent sees (filter_view hook).

All text (task, actions, tool results, feedback) is always kept, and the newest image-bearing
event (the current observation) is never touched. Only images in earlier events are acted on:

  keep_last   number of most recent history *observations* (image-bearing events) whose images
              stay as they are; None = all (the policy is then NoOp unless dedup is on).
              0 = text-only history. A doc `view_pages` returning 4 pages counts as one observation.
  old         what happens to images older than that: "drop" (replaced by one short placeholder
              line per event), "downscale" (replaced by a resized copy, `scale` per side) or
              "summary" (replaced by a short text memory the same VLM writes after LOOKING AT that image:
              the "visual-aware text summary" baseline of review exp A; one auxiliary call per image,
              sent through the proxy as usage_id=condenser so its cost is counted separately).
  block       evict in blocks of this many observations instead of one per step. block=1 is a
              sliding window (the prompt prefix changes every step => prefix-cache misses);
              block=B keeps the prompt append-only for B-1 of every B steps.
  dedup       perceptual-hash distance; a history image whose next image is within this distance
              (near-identical screen) is dropped. None = off. Needs the image files (file transport).
  recall      offer a `recall(id)` tool. Dropped images are then replaced by a numbered note
              ("... (id=7); call `recall` with id=7 ...", registered as a memory segment) instead of the
              fixed placeholder, and recall appends a copy of that observation's original image(s) as a
              new tool result at the END of the prompt (append-only: no prefix-cache invalidation).
              The id is the env step that produced the observation. Recalled copies are ordinary
              observations afterwards (they age out of the window like any other).
  links       ANALYSIS ONLY (uses gold annotations; AndroTMem ReplayEnv): which history screenshots the
              current gold step depends on comes from its `extra_info.links` (`source` = gold step_index).
              "oracle" keeps only those (plus the current screen); "drop" removes only those. Re-decided
              every step (an image dropped now can come back later), so not prefix-cache friendly.
              Cannot be combined with keep_last.

  budget      visual-token budget for history images (review exp B / P3: compare strategies at equal
              cost, not equal image counts): an int, or "oracle" = per step, the token cost of the
              screenshots the current gold step depends on (AndroTMem links), so that recent / random /
              uniform selections are matched to the oracle set's budget at every decision point.
  select      how `budget` is spent: "recent" (newest first), "random" (seeded per episode + step,
              reproducible), "uniform" (evenly spaced over the history), "oracle_value" (DESIGN CHECK
              ONLY, uses gold annotations; Belady-style: images that are needed again, soonest next use
              first - AndroTMem: the source of a link from the current or a later gold step, next use =
              the earliest such step; doc QA: a gold evidence page - then the rest newest first). If even this cannot beat "recent" at the same budget,
              choosing WHAT to keep is not worth a method (plan.md §0, keep-vs-re-read).
              "value" (THE METHOD's "what to keep", online, no gold): score = recency + 0.5 if the
              image cannot be re-acquired from the environment (a GUI screen; a document page can be
              re-viewed) + 0.5 per later re-view of the same page (max 2) - 0.5 if it is a near
              duplicate of the next history image; highest scores kept.
              Unselected images get `old` (dropped, downscaled, or summarized).
  rewrite     THE METHOD's "when to change the context" (with an int budget): "every_step" re-selects
              at every call (the prompt changes whenever the window moves); "batched" holds every
              image it has admitted and only evicts when the held images exceed the budget, then in
              one batch down to `low_water` x budget (lowest `select` order first). Between evictions
              the prompt only grows, so the prefix cache stays valid (results-1007 §6-7: 95% of
              recomputation under budgets comes from rewrites).
  fill        with links=drop: "other_task" replaces each dropped dependency screenshot with a screenshot
              from a DIFFERENT task (same size class), so the prompt keeps Full's visual budget and only
              the evidence is gone. With links=drop and old=summary the dependency screenshots are
              instead replaced by a text summary of themselves (image removed, its facts kept).

Configs: policy: hist_images, policy_cfg: {keep_last: 3, old: drop, block: 1, dedup: null}.
Backend must be openhands (this policy acts on the OpenHands View; minimal backend is not supported).
Images must be sent as file:// URLs (image_transport: file); data: URLs are left untouched.

Every replaced original is removed from expected_contents(), every resized copy is registered as a
segment (kind/step of the original, so the ledger counts it as hist_image), and evictions / resizes
are logged as memory ops (evict / compress).
"""
from __future__ import annotations

import re

import threading
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

from vagent.core.types import Kind, Observation, Segment, ToolSpec
from vagent.memory.base import Budget, ContextPolicy, EpisodeState

PLACEHOLDER = "[earlier screenshot omitted from history]"
SUMMARY_MAX_TOKENS = 160
MAX_SUMMARY_TRIES = 2
SUMMARY_NOTE = "[earlier screenshot (step {step}), summarized: {text}]"
SUMMARY_PROMPT = ("An agent is working on this task: {task}\n"
                  "This image is a screen it saw earlier; the image itself will be removed from its memory. "
                  "In at most 60 words, write down what the agent may need later from this screen: which app or "
                  "page it is, the key visible text, names, numbers and values, what is selected or entered, and "
                  "any state such as success or error messages. Facts only, no advice.")
PLACEHOLDER_DUP = "[screenshot omitted: nearly identical to the next one]"
RECALL_NOTE = "[earlier screenshot omitted from history (id={id}); call `recall` with id={id} to view it again]"
RECALL_SCHEMA = {"type": "object", "properties": {"id": {"type": "integer", "description":
                 "The id given in an omission note, e.g. 7 for '(id=7)'."}},
                 "required": ["id"], "additionalProperties": False}


def link_source(link) -> int | None:
    """Gold step index a link points to. `source` may be an int, a numeric string or e.g. 'step_3'."""
    import re
    v = link.get("source") if isinstance(link, dict) else link
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, str):
        m = re.findall(r"\d+", v)
        return int(m[-1]) if m else None
    return None


def resolve_link_source(link, index_of: dict[str, int]) -> int | None:
    """Position (0-based) of the gold step a link points to.

    In the real AndroTMem GT `source` is the step_index of the source step, and step_index values are
    UUIDs (only the first step is "1"), so the source must be looked up, never parsed: pulling digits
    out of a UUID gives a meaningless number. Values that match no step_index are read as a position
    only if they look like one (3, "3", "step_3")."""
    v = link.get("source") if isinstance(link, dict) else link
    if v is None or isinstance(v, bool):
        return None
    if str(v) in index_of:
        return index_of[str(v)]
    if isinstance(v, str) and not re.fullmatch(r"(?:step[_-]?)?\d+", v.strip(), flags=re.I):
        return None
    return link_source(link)


def gold_pos_of(meta: dict, index_of: dict[str, int] | None = None) -> int | None:
    """Gold step position of a segment: `gold_pos` (recorded since 2026-10-05), else its step_index mapped."""
    if meta.get("gold_pos") is not None:
        return int(meta["gold_pos"])
    gs = meta.get("gold_step")
    if gs is None:
        return None
    if index_of is not None and str(gs) in index_of:
        return index_of[str(gs)]
    return gs if isinstance(gs, int) else None


def _url_path(url: str) -> str | None:
    if not url.startswith("file://"):
        return None
    return str(Path(unquote(urlparse(url).path)).resolve())


class HistoryImagesPolicy(ContextPolicy):
    name = "hist_images"
    injected_texts = (PLACEHOLDER, PLACEHOLDER_DUP)

    def __init__(self, env=None, keep_last: int | None = None, old: str = "drop", scale: float = 0.5,
                 block: int = 1, dedup: int | None = None, recall: bool = False, links: str | None = None,
                 budget: int | str | None = None, select: str = "recent", fill: str | None = None,
                 rewrite: str = "every_step", low_water: float = 0.5, vision: dict | None = None, **cfg):
        super().__init__(env, **cfg)
        if old not in ("drop", "downscale", "summary"):
            raise ValueError(f"hist_images.old must be drop|downscale|summary, got {old!r}")
        if keep_last is not None and keep_last < 0:
            raise ValueError("hist_images.keep_last must be >= 0 or null")
        if block < 1:
            raise ValueError("hist_images.block must be >= 1")
        self.keep_last, self.old, self.scale, self.block, self.dedup = keep_last, old, float(scale), int(block), dedup
        self.recall = bool(recall)
        if links not in (None, "oracle", "drop"):
            raise ValueError(f"hist_images.links must be null|oracle|drop, got {links!r}")
        if links is not None and keep_last is not None:
            raise ValueError("hist_images.links cannot be combined with keep_last")
        self.links = links
        if budget is not None:
            if budget != "oracle" and not (isinstance(budget, int) and budget >= 0):
                raise ValueError("hist_images.budget must be a non-negative int or 'oracle'")
            if keep_last is not None or links is not None:
                raise ValueError("hist_images.budget cannot be combined with keep_last or links")
        if select not in ("recent", "random", "uniform", "oracle_value", "value"):
            raise ValueError(f"hist_images.select must be recent|random|uniform|oracle_value|value, got {select!r}")
        if rewrite not in ("every_step", "batched"):
            raise ValueError(f"hist_images.rewrite must be every_step|batched, got {rewrite!r}")
        if rewrite == "batched" and not isinstance(budget, int):
            raise ValueError("hist_images.rewrite: batched needs an int budget")
        if rewrite == "batched" and select not in ("recent", "value"):
            raise ValueError("hist_images.rewrite: batched supports select recent|value")
        if not 0 <= low_water <= 1:
            raise ValueError("hist_images.low_water must be in [0, 1]")
        self.rewrite, self.low_water = rewrite, float(low_water)
        self._held: set[str] = set()      # batched: image paths admitted and not evicted
        self._seen: set[str] = set()      # batched: every history image path ever considered
        if fill not in (None, "other_task"):
            raise ValueError(f"hist_images.fill must be null|other_task, got {fill!r}")
        if fill is not None and links != "drop":
            raise ValueError("hist_images.fill needs links: drop")
        self.budget, self.select, self.fill = budget, select, fill
        v = {"patch_size": 16, "merge_size": 2, "min_pixels": 3136, "max_pixels": 1003520, **(vision or {})}
        self._vision = v
        self._tok_cache: dict[str, int] = {}
        self._fillers: dict[str, Segment] = {}
        self._filler_pool: list[Path] | None = None
        self.budget_log: list[dict] = []        # per decision point: budget, tokens kept, images kept/total
        self.alloc_s, self.n_alloc = 0.0, 0          # controller wall time over all decisions (store_state)
        self._link_dropped: set[str] = set()   # links mode: original ids dropped in the last prompt
        self.implicit_evict_reason = (f"hist_images(k={keep_last},{old},block={block},dedup={dedup},"
                                      f"recall={self.recall},links={self.links},budget={budget},"
                                      f"select={select},fill={fill})")
        self._lock = threading.Lock()
        self._omitted: set[str] = set()       # original segment ids not in the prompt any more
        self._small: dict[str, Segment] = {}  # original id -> registered downscaled segment
        self._dup_cache: dict[tuple[str, str], bool] = {}
        self._credited: set[str] | None = None  # image ids the ledger will credit (see _finish)
        self._image_ids_all: set[str] = set()
        self._notes: dict[int, Segment] = {}   # recall mode: env step -> registered omission note
        self.n_recalls = 0
        self._summaries: dict[str, Segment] = {}  # summary mode: original image id -> registered summary
        self._summary_tries: dict[str, int] = {}  # summary mode: attempts per image (failures are not cached)
        self._summaries_in_prompt: set[str] = set()  # summary ids the last filter_view actually emitted
        self.aux_llm: tuple[str, str] | None = None  # (proxy base url for usage_id=condenser, model)
        self.n_summary_calls = self.n_summary_failures = 0

    @property
    def needs_aux_llm(self) -> bool:
        return self.old == "summary"

    def set_aux_llm(self, base_url: str, model: str) -> None:
        self.aux_llm = (base_url, model)

    # ---- helpers ---------------------------------------------------------------------------------
    def _segments_by_path(self) -> dict[str, Segment]:
        reg = getattr(self.env, "registry", None)
        if reg is None:
            return {}
        with reg._lock:
            entries = list(reg.images)
        out: dict[str, Segment] = {}
        for e in entries:
            out.setdefault(e.path, e.seg)  # first registration wins (same file re-emitted later)
        return out

    def _near_dup(self, a: str, b: str, thr: int | None = None) -> bool:
        thr = self.dedup if thr is None else thr
        key = (a, b, thr)
        if key not in self._dup_cache:
            from PIL import Image

            from vagent.core.vision import perceptual_hash
            try:
                with Image.open(a) as ia, Image.open(b) as ib:
                    self._dup_cache[key] = (perceptual_hash(ia) - perceptual_hash(ib)) <= thr
            except OSError:
                self._dup_cache[key] = False
        return self._dup_cache[key]

    def _downscaled(self, seg: Segment) -> Segment:
        if seg.id not in self._small:
            from PIL import Image
            src = Path(seg.image_path)
            out_dir = Path(getattr(self.env, "media_dir", src.parent))
            dst = out_dir / f"hist_{seg.id.replace('/', '_')}_x{self.scale:g}.png"
            with Image.open(src) as im:
                w, h = im.size
                im.convert("RGB").resize((max(1, round(w * self.scale)), max(1, round(h * self.scale))),
                                         Image.LANCZOS).save(dst)
            small = Segment(id=f"{seg.id}@x{self.scale:g}", kind=seg.kind, step=seg.step,
                            image_path=str(dst.resolve()), meta={"downscaled_from": seg.id, "scale": self.scale})
            self.env.registry.register(small)
            self._small[seg.id] = small
        return self._small[seg.id]

    def _img_tokens(self, path: str | None) -> int:
        """Visual tokens of one image as the model sees it (Qwen smart_resize with the serve-config pixels, or the
        reader's own HF processor when the policy `vision` block says `counter: hf`; see vagent.core.vision)."""
        if not path:
            return 0
        if path not in self._tok_cache:
            from PIL import Image

            from vagent.core.vision import image_tokens_for
            try:
                with Image.open(path) as im:
                    w, h = im.size
                self._tok_cache[path] = image_tokens_for(self._vision, w, h)  # v10: `counter: hf` for non-Qwen readers
            except Exception:
                self._tok_cache[path] = 0
        return self._tok_cache[path]

    def _select_within_budget(self, items: list, budget: int, valuable: dict | None = None) -> set:
        """items: [(key, tokens)] oldest first. Returns the keys kept, total tokens <= budget."""
        import hashlib
        import random
        order = list(range(len(items)))
        if self.select == "recent":
            order = order[::-1]
        elif self.select == "value":  # highest online value first (ties newest)
            sc = valuable or {}
            order = sorted(order, key=lambda i: (-sc.get(items[i][0], 0.0), -i))
        elif self.select == "oracle_value":  # needed again: soonest next use first (ties newest); then newest
            val = valuable or {}
            need = sorted((i for i in order if items[i][0] in val), key=lambda i: (val[items[i][0]], -i))
            order = need + [i for i in order[::-1] if items[i][0] not in val]
        elif self.select == "random":
            seed = int(hashlib.sha1(f"{self.env.episode_id}|{getattr(self.env, 'step_idx', 0)}".encode())
                       .hexdigest()[:12], 16)
            random.Random(seed).shuffle(order)
        else:  # uniform: as many as fit at the average cost, evenly spaced, newest included
            avg = max(1, sum(t for _, t in items) // max(len(items), 1))
            n = min(len(items), budget // avg)
            if n <= 0:
                return set()
            step = len(items) / n
            order = sorted({len(items) - 1 - int(i * step) for i in range(n)}, reverse=True)
            order += [i for i in range(len(items) - 1, -1, -1) if i not in order]
        kept, used = set(), 0
        for i in order:
            key, tok = items[i]
            if used + tok <= budget:
                kept.add(key)
                used += tok
        return kept

    def _filler(self, seg: Segment) -> Segment | None:
        """A screenshot from a DIFFERENT task, standing in for a dropped dependency screenshot."""
        if seg.id in self._fillers:
            return self._fillers[seg.id]
        import hashlib
        env = self.env
        root = Path(getattr(env, "image_root", "") or "")
        if self._filler_pool is None:
            own = {s.get("image_name") for s in (getattr(env, "steps", None) or [])}
            try:
                self._filler_pool = sorted(p for p in root.glob("*.png") if p.name not in own)
            except OSError:
                self._filler_pool = []
        pool = self._filler_pool
        if not pool:
            return None
        h = int(hashlib.sha1(seg.id.encode()).hexdigest()[:12], 16)
        for k in range(len(pool)):  # skip empty files (the official zip ships two)
            cand = pool[(h + k) % len(pool)]
            try:
                if cand.stat().st_size > 0:
                    break
            except OSError:
                continue
        else:
            return None
        f = Segment(id=f"{seg.id}@filler", kind=seg.kind, step=seg.step, image_path=str(cand.resolve()),
                    meta={"filler_for": seg.id})
        self.env.registry.register(f)
        self._fillers[seg.id] = f
        return f

    def _task_text(self) -> str:
        env = self.env
        return str(getattr(env, "instruction", None) or getattr(env, "question", None) or "")

    def _summary(self, seg: Segment) -> Segment | None:
        """The registered text memory for one history image (written once, by the VLM, looking at it)."""
        if seg.id in self._summaries:
            return self._summaries[seg.id]
        if self.aux_llm is None:
            return None
        # a failed summary used to be retried at EVERY later step for every failed image: with a dead
        # server one episode made 870 summary calls for 28 agent calls (2026-10-08). At most 2 tries.
        if self._summary_tries.get(seg.id, 0) >= MAX_SUMMARY_TRIES:
            return None
        self._summary_tries[seg.id] = self._summary_tries.get(seg.id, 0) + 1
        import httpx

        from vagent.core.vision import file_url
        base, model = self.aux_llm
        prompt = SUMMARY_PROMPT.format(task=self._task_text())
        body = {"model": model, "max_tokens": SUMMARY_MAX_TOKENS,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": file_url(Path(seg.image_path))}}]}]}
        self.n_summary_calls += 1
        try:
            r = httpx.post(base.rstrip("/") + "/chat/completions", json=body, timeout=600)
            r.raise_for_status()
            text = (r.json()["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            self.n_summary_failures += 1
            return None
        if not text:
            self.n_summary_failures += 1
            return None
        step = seg.step
        mem = Segment(id=f"{seg.id}@summary", kind=Kind.MEMORY, step=step,
                      text=SUMMARY_NOTE.format(step=step, text=" ".join(text.split())),
                      meta={"summary_of": seg.id})
        self.env.registry.register(mem)
        self._summaries[seg.id] = mem
        self.record_op("summarize", [seg.id], new_ids=[mem.id], reason="visual-aware summary (aux VLM call)")
        return mem

    # ---- recall ------------------------------------------------------------------------------------
    def _note(self, step: int) -> Segment:
        """The numbered omission note for observation `step` (registered once, kind=memory)."""
        if step not in self._notes:
            seg = Segment(id=f"{self.env.episode_id}/recall_note{step:04d}", kind=Kind.MEMORY, step=step,
                          text=RECALL_NOTE.format(id=step), meta={"recall_note_for_step": step})
            self.env.registry.register(seg)
            self._notes[step] = seg
        return self._notes[step]

    def _index_of(self) -> dict[str, int]:
        return {str(s.get("step_index")): i for i, s in enumerate(getattr(self.env, "steps", None) or [])}

    def current_dependencies(self) -> set:
        """Gold step POSITIONS the current gold step depends on (links mode)."""
        st = getattr(self.env, "current_gold", None)
        if st is None:
            return set()
        index_of = self._index_of()
        cur = getattr(self.env, "cursor", None)
        if cur is None:
            cur = index_of.get(str(st.get("step_index")))
        out = set()
        for ln in ((st.get("extra_info") or {}).get("links") or []):
            src = resolve_link_source(ln, index_of)
            if src is not None and (cur is None or src < cur):
                out.add(src)
        return out

    def _online_values(self, items: list, path_of: dict, by_path: dict) -> dict:
        """select=value: score per history image from signals available now (no gold annotations)."""
        n = len(items)
        page_of = {}
        for key, _t in items:
            sg = by_path.get(path_of[key])
            if sg is not None and sg.meta.get("page") is not None:
                page_of[key] = (sg.meta.get("doc_id"), sg.meta.get("page"))
        scores = {}
        for i, (key, _t) in enumerate(items):
            s = (i + 1) / n                                        # recency
            if key not in page_of:
                s += 0.5                                           # cannot be re-acquired from the env
                if i + 1 < n and path_of[key] and path_of[items[i + 1][0]] and \
                        self._near_dup(path_of[key], path_of[items[i + 1][0]], thr=4):
                    s -= 0.5                                       # the next screen shows the same
            else:
                later = sum(1 for k2, _ in items[i + 1:] if page_of.get(k2) == page_of[key])
                s += 0.5 * min(later, 2)                           # the agent came back to this page
            scores[key] = s
        return scores

    def _batched_keep(self, items: list, path_of: dict, budget: int, scores: dict) -> tuple[set, int]:
        """rewrite=batched: admit new images; evict only when over budget, then down to low_water."""
        with self._lock:
            for key, _t in items:
                p = path_of[key]
                if p is not None and p not in self._seen:
                    self._seen.add(p)
                    self._held.add(p)
            held = [(i, key, t) for i, (key, t) in enumerate(items) if path_of[key] in self._held]
            total = sum(t for _i, _k, t in held)
            evicted = 0
            if total > budget:
                target = self.low_water * budget
                if self.select == "value":
                    order = sorted(held, key=lambda x: (scores.get(x[1], 0.0), x[0]))  # lowest value first
                else:
                    order = sorted(held, key=lambda x: x[0])                          # oldest first
                for _i, key, t in order:
                    if total <= target:
                        break
                    p = path_of[key]
                    if p in self._held:
                        self._held.discard(p)
                        evicted += 1
                    total -= t
            kept = {key for key, _t in items if path_of[key] in self._held}
        return kept, evicted

    def _text_for(self, seg: Segment) -> Segment:
        """The text segment emitted for an image replaced by text (subclasses: a shorter form at a lower level)."""
        return self._summaries[seg.id]

    def _text_segments(self) -> list:
        """Every text segment that can stand for an image (those not emitted are idle for expected_contents)."""
        return list(self._summaries.values())

    def _gone_action(self, path: str | None, gone: str) -> str:
        """What an image outside the kept set becomes (subclasses may drop some instead, see hist_text)."""
        return gone

    def future_dependencies(self) -> dict:
        """{gold position before the cursor: its NEXT use} - the earliest current-or-later gold step
        that links to it (oracle_value)."""
        steps = getattr(self.env, "steps", None) or []
        index_of = self._index_of()
        cur = getattr(self.env, "cursor", None)
        if cur is None:
            return {}
        out: dict[int, int] = {}
        for pos in range(cur, len(steps)):
            for ln in ((steps[pos].get("extra_info") or {}).get("links") or []):
                src = resolve_link_source(ln, index_of)
                if src is not None and src < cur:
                    out.setdefault(src, pos)
        return out

    def _evidence_pages(self) -> set:
        ev = (getattr(self.env, "info", None) or {}).get("evidence_pages") or []
        if isinstance(ev, str):
            import ast
            try:
                ev = ast.literal_eval(ev)
            except Exception:
                ev = []
        return {int(p) for p in ev if str(p).lstrip("-").isdigit()}

    def tools(self) -> list:
        if not self.recall:
            return []
        return [ToolSpec("recall", "Show again the original screenshot(s) of an earlier observation that was "
                                   "omitted from the history. Use the id from the omission note.",
                         RECALL_SCHEMA, self._t_recall)]

    def _t_recall(self, args) -> Observation:
        env = self.env
        sid = int(args["id"])
        with env.registry._lock:
            originals = [e.seg for e in env.registry.images
                         if e.seg.step == sid and e.seg.kind == Kind.OBS_IMAGE
                         and "downscaled_from" not in e.seg.meta and "recalled_from" not in e.seg.meta]
        if not originals:
            return env.error_obs(f"No earlier screenshot with id={sid}.")
        segs = [env.text_seg(f"[recalled screenshot id={sid}]", tool_result=True)]
        copies = []
        for o in originals:
            c = env.image_seg(o.image_path, copy=True, recalled_from=o.id, recalled_step=sid)
            copies.append(c)
            segs.append(c)
        self.n_recalls += 1
        self.record_op("retrieve", [o.id for o in originals], new_ids=[c.id for c in copies],
                       reason=f"recall(id={sid})")
        return Observation(segments=segs)

    def store_state(self):
        out = {}
        if self.recall:
            out["n_recalls"] = self.n_recalls
        if self.old == "summary":
            out.update({"n_summary_calls": self.n_summary_calls, "n_summary_failures": self.n_summary_failures})
        if self.budget is not None:
            out.update({"alloc_s": self.alloc_s, "n_alloc": self.n_alloc})
        if self.budget is not None and self.budget_log:
            out["budget_last"] = self.budget_log[-1]
            out["budget_n"] = len(self.budget_log)
        return out or None

    @staticmethod
    def _content_of(ev):
        """(content list, kind) for events that carry images, else (None, None)."""
        obs = getattr(ev, "observation", None)
        if obs is not None and hasattr(obs, "content"):
            return list(obs.content), "obs"
        msg = getattr(ev, "llm_message", None)
        if msg is not None and isinstance(getattr(msg, "content", None), list):
            return list(msg.content), "msg"
        return None, None

    @staticmethod
    def _with_content(ev, kind: str, content: list):
        if kind == "obs":
            return ev.model_copy(update={"observation": ev.observation.model_copy(update={"content": content})})
        return ev.model_copy(update={"llm_message": ev.llm_message.model_copy(update={"content": content})})

    # ---- ContextPolicy ---------------------------------------------------------------------------
    def filter_view(self, view):
        from openhands.sdk import ImageContent, TextContent
        events = list(view.events)
        emitted_summaries: set[str] = set()
        with self._lock:  # every exit path (incl. the early returns below) starts from "none emitted"
            self._summaries_in_prompt = set()
        # image-bearing events, oldest first: (event index, [(content index, url index, url)])
        groups: list[tuple[int, list[tuple[int, int, str]]]] = []
        for i, ev in enumerate(events):
            content, _ = self._content_of(ev)
            if not content:
                continue
            imgs = [(ci, ui, u) for ci, c in enumerate(content) if isinstance(c, ImageContent)
                    for ui, u in enumerate(c.image_urls)]
            if imgs:
                groups.append((i, imgs))
        by_path = self._segments_by_path()
        # recall results (copies made by `recall`) are not observations: they neither count toward the
        # window nor can they push the current screen out. They stay visible until the next real
        # observation arrives, then their images are dropped (a change near the end of the prompt only).
        def _is_recall(imgs) -> bool:
            segs = [by_path.get(_url_path(u)) for _ci, _ui, u in imgs]
            return bool(segs) and all(sg is not None and "recalled_from" in sg.meta for sg in segs)
        recall_groups = [g for g in groups if _is_recall(g[1])]
        groups = [g for g in groups if not _is_recall(g[1])]
        act: dict[tuple[int, int, int], str] = {}
        if groups:
            cur_ei = groups[-1][0]
            for ei, imgs in recall_groups:
                if ei < cur_ei:
                    for ci, ui, _u in imgs:
                        act[(ei, ci, ui)] = "recall_done"
        if len(groups) < 2 and not act:
            return self._finish(view, events)
        history = groups[:-1]
        n_old = 0
        if self.keep_last is not None:
            n_old = max(0, len(history) - self.keep_last)
            n_old = (n_old // self.block) * self.block
        # action per (event, content index, url index): "drop" | "small" | "dup" | "recall_done"
        for gi, (ei, imgs) in enumerate(history):
            for ci, ui, _u in imgs:
                if gi < n_old:
                    act[(ei, ci, ui)] = {"drop": "drop", "downscale": "small", "summary": "summary"}[self.old]
        if self.links is not None:
            deps = self.current_dependencies()
            index_of = self._index_of()
            link_dropped = set()
            for ei, imgs in history:
                for ci, ui, u in imgs:
                    sg = by_path.get(_url_path(u))
                    gs = gold_pos_of(sg.meta, index_of) if sg is not None else None
                    if gs is None:
                        continue
                    if (gs not in deps) if self.links == "oracle" else (gs in deps):
                        if self.links == "drop" and self.fill == "other_task":
                            act[(ei, ci, ui)] = "filler"
                        elif self.links == "drop" and self.old == "summary":
                            act[(ei, ci, ui)] = "summary"
                        else:
                            act[(ei, ci, ui)] = "drop"
                        link_dropped.add(sg.id)
            with self._lock:  # restored images are back in the prompt: forget they were omitted
                self._omitted -= (self._link_dropped - link_dropped)
                self._link_dropped = link_dropped
        if self.budget is not None and history:
            t_alloc = time.perf_counter()   # 2026-10-30: controller time per decision (scoring + allocation)
            items, keys_by_gold, valuable = [], {}, {}  # valuable: key -> next use
            index_of = self._index_of()
            if self.select == "oracle_value":
                fut, ev_pages = self.future_dependencies(), self._evidence_pages()
            for ei, imgs in history:
                for ci, ui, u in imgs:
                    key = (ei, ci, ui)
                    items.append((key, self._img_tokens(_url_path(u))))
                    sg = by_path.get(_url_path(u))
                    if sg is not None:
                        gp = gold_pos_of(sg.meta, index_of)
                        keys_by_gold.setdefault(gp, []).append(key)
                        if self.select == "oracle_value":
                            if gp is not None and gp in fut:
                                valuable[key] = fut[gp]
                            elif sg.meta.get("page") in ev_pages:
                                valuable[key] = 0
            path_of = {(ei, ci, ui): _url_path(u) for ei, imgs in history for ci, ui, u in imgs}
            if self.select == "value":
                valuable = self._online_values(items, path_of, by_path)
            if self.budget == "oracle":
                deps = self.current_dependencies()
                tok = dict(items)
                b = sum(tok[k] for g in deps for k in keys_by_gold.get(g, []))
            else:
                b = int(self.budget)
            evicted_now = 0
            if self.rewrite == "batched":
                kept, evicted_now = self._batched_keep(items, path_of, b, valuable)
            else:
                kept = self._select_within_budget(items, b, valuable)
            self.alloc_s += time.perf_counter() - t_alloc
            self.n_alloc += 1
            gone = {"drop": "drop", "downscale": "small", "summary": "summary"}[self.old]
            for key, _t in items:
                if key not in kept:
                    act[key] = self._gone_action(path_of[key], gone)  # e.g. summarized instead of dropped
            self.budget_log.append({"step": getattr(self.env, "step_idx", None), "budget": b,
                                    "kept_tokens": sum(t for k, t in items if k in kept),
                                    "kept": len(kept), "history_images": len(items),
                                    "valuable": len(valuable), "valuable_kept": len(set(valuable) & kept),
                                    "evicted_now": evicted_now})
        if self.dedup is not None and len(groups) >= 2:
            seq = [(ei, ci, ui, _url_path(u)) for ei, imgs in groups for ci, ui, u in imgs]
            for (ei, ci, ui, p), (_, _, _, pn) in zip(seq[:-1], seq[1:]):
                if ei == groups[-1][0] or p is None or pn is None:
                    continue  # never touch the current observation
                if act.get((ei, ci, ui)) != "drop" and self._near_dup(p, pn):
                    act[(ei, ci, ui)] = "dup"
        if not act:
            return self._finish(view, events)
        new_events = list(events)
        newly_omitted, newly_small, dup_ids, recall_done = [], [], [], []
        with self._lock:
            for ei in sorted({k[0] for k in act}):
                content, kind = self._content_of(events[ei])
                out: list = []
                note_added = set()
                for ci, c in enumerate(content):
                    if not isinstance(c, ImageContent):
                        out.append(c)
                        continue
                    keep_urls = []
                    for ui, u in enumerate(c.image_urls):
                        a = act.get((ei, ci, ui))
                        path = _url_path(u)
                        seg = by_path.get(path) if path else None
                        if a is None or path is None or (a == "small" and seg is None):
                            keep_urls.append(u)  # untouched (or not ours to change)
                        elif a == "small":
                            keep_urls.append(Path(self._downscaled(seg).image_path).as_uri())
                            if seg.id not in self._omitted:
                                newly_small.append(seg.id)
                                self._omitted.add(seg.id)
                        elif a == "filler" and seg is not None and self._filler(seg) is not None:
                            keep_urls.append(Path(self._fillers[seg.id].image_path).as_uri())
                            if seg.id not in self._omitted:
                                newly_omitted.append(seg.id)
                                self._omitted.add(seg.id)
                        elif a == "summary" and seg is not None and self._summary(seg) is not None:
                            mem = self._text_for(seg)
                            tp = (mem.meta or {}).get("thumb_path")
                            if tp:   # v11: a composite rung (hist_learned thumb_text): thumbnail image, then its text
                                if keep_urls:
                                    out.append(c.model_copy(update={"image_urls": keep_urls}))
                                    keep_urls = []
                                out.append(ImageContent(image_urls=[Path(tp).as_uri()]))
                                out.append(TextContent(text=mem.text))
                            elif mem.image_path and not mem.text:   # v10: an image-kind rung (hist_thumb_ladder)
                                keep_urls.append(Path(mem.image_path).as_uri())
                            else:
                                out.append(TextContent(text=mem.text))
                            emitted_summaries.add(mem.id)
                            if seg.id not in self._omitted:
                                newly_omitted.append(seg.id)
                                self._omitted.add(seg.id)
                        elif a == "recall_done":
                            if seg is not None and seg.id not in self._omitted:
                                recall_done.append(seg.id)
                                self._omitted.add(seg.id)
                        else:
                            note = PLACEHOLDER if a in ("drop", "summary") else PLACEHOLDER_DUP  # summary failed -> placeholder
                            if a == "drop" and self.recall and seg is not None:
                                note = self._note(seg.step).text
                            if note not in note_added:
                                out.append(TextContent(text=note))
                                note_added.add(note)
                            if seg is not None and seg.id not in self._omitted:
                                (newly_omitted if a in ("drop", "summary") else dup_ids).append(seg.id)
                                self._omitted.add(seg.id)
                    if keep_urls:
                        out.append(c.model_copy(update={"image_urls": keep_urls}))
                new_events[ei] = self._with_content(events[ei], kind, out)
        if newly_omitted:
            reason = (f"links={self.links}: {'not a' if self.links == 'oracle' else 'a'} dependency of the current gold step"
                      if self.links else f"older than last {self.keep_last} observations")
            self.record_op("evict", newly_omitted, reason=reason)
        if recall_done:
            self.record_op("evict", recall_done, reason="recalled image: a newer observation arrived")
        if dup_ids:
            self.record_op("evict", dup_ids, reason=f"near-duplicate of next image (phash<={self.dedup})")
        for sid in newly_small:
            self.record_op("compress", [sid], new_ids=[self._small[sid].id], reason=f"downscale x{self.scale:g}")
        with self._lock:  # a summary is only in the prompt while its image is out (links mode re-decides)
            self._summaries_in_prompt = emitted_summaries
        return self._finish(view.model_copy(update={"events": new_events}), new_events)

    def _finish(self, view, events):
        """Record which registered images the ledger will credit for this exact prompt: replay the
        ledger's own matcher (path match, ties broken by order) over the final image sequence."""
        from openhands.sdk import ImageContent

        from vagent.profiling.ledger import _ImageMatcher
        reg = getattr(self.env, "registry", None)
        if reg is None:
            return view
        with reg._lock:
            entries = list(reg.images)
        matcher = _ImageMatcher(entries, 0)
        credited: set[str] = set()
        for ev in events:
            content, _ = self._content_of(ev)
            for c in content or []:
                if isinstance(c, ImageContent):
                    for u in c.image_urls:
                        p = _url_path(u)
                        e = matcher._pick([x for x in matcher.entries if x.path == p]) if p else None
                        if e is not None:
                            credited.add(e.seg.id)
        with self._lock:
            self._image_ids_all = {e.seg.id for e in entries}
            self._credited = credited
        return view

    def build(self, state: EpisodeState, budget: Budget) -> list[dict]:
        raise NotImplementedError("hist_images acts on the OpenHands View; use backend: openhands")

    def expected_contents(self) -> set[str] | None:
        if self.env is None:
            return None
        with self._lock:
            if self._credited is None:  # before the first filter_view: nothing replaced yet
                return self.env.registry.all_ids()
            # all text segments + exactly the images this prompt carries (as the ledger credits them);
            # images registered after the last filter_view (current observation) are included too
            all_ids = self.env.registry.all_ids()
            with self.env.registry._lock:
                img_ids = {e.seg.id for e in self.env.registry.images}
            new_imgs = img_ids - self._image_ids_all
            idle_summaries = {s.id for s in self._text_segments()} - self._summaries_in_prompt
            return ((all_ids - img_ids) - idle_summaries) | self._credited | (new_imgs - self._omitted)
