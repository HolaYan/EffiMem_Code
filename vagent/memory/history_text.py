"""HistoryTextPolicy (2026-10-11): history screenshots as verbatim screen text (AndroTMem XML).

Everything of HistoryImagesPolicy
is inherited unchanged; this class only ADDS options. With none of them set it behaves exactly like
`hist_images` (same config -> same prompts), so the method's earlier runs stay reproducible and every new
option can be switched off.

  old: xml_text     an image that leaves the prompt (evicted by budget / keep_last, or a dropped dependency
                    with links: drop) is replaced by the verbatim text of that screen from its UI-hierarchy
                    XML (vagent/memory/xml_text.py) instead of a placeholder or a VLM summary: no model call,
                    nothing paraphrased. Screens without XML (or with no visible text) fall back to the
                    plain placeholder, as a failed summary does. Uses the same replacement path as
                    `old: summary`, so it is directly comparable with the summary baselines:
                      keep_last: 0, old: xml_text            -> condition a (all history screens as text)
                      links: drop, old: xml_text             -> B-text (exp B with verbatim text, oracle)
                      budget: N, select: value, rewrite: batched, old: xml_text -> the method, evicted -> text
  convert: coverage (with rewrite: batched and old: xml_text) - condition a': a history screen whose XML
                    coverage >= `coverage_min` is turned into text as soon as it leaves the current
                    observation, whatever its value, and never takes image budget; the others are kept /
                    evicted by the budget as before. Hard rule.
  w_text            (with select: value and old: xml_text) - the "can be replaced by text" term of the value
                    score, soft version of a': score -= w_text * coverage for screens that cannot be re-acquired
                    from the environment (GUI). With w_text = 0.5 this is the "recovery cost" form of the
                    existing +0.5 "cannot be re-acquired" term: +0.5 * (1 - coverage). 0 = the current method.
                    Lowering the value of text-heavy screens only makes sense if their text survives
                    eviction, hence old: xml_text is required.
  oracle_state      ANALYSIS ONLY (gold annotations): append, right before the current screenshot, a block
                    listing the verbatim text of every earlier screen that the current or a later gold step
                    links to with a relation in `state_relations` (default context_use, entity_binding),
                    soonest next use first, capped at `state_max_chars`. Upper bound for a "global state as
                    memory index" (proposal.md §9.8): if even this does not help, the model-maintained version
                    is not built.
  xml_max_chars     cap per screen for the distilled text (default 1000 characters).
  text_source       (2026-10-16) where the verbatim screen text comes from: "xml" (default, the UI-hierarchy XML,
                    the structured auxiliary setting) or "ocr" (the screenshot itself, vagent/memory/ocr_text.py;
                    needs ocr: {dir: <ocr_precompute.py output>, min_score: 0.5}). Same prompt template; OCR cannot
                    be combined with convert / w_text / oracle_state (they read the XML). `old: ocr_text` is a
                    shorthand for old: xml_text + text_source: ocr. Default xml: earlier configs are unchanged.
                    (2026-10-19) "pdf": document pages, the PDF text layer of the evicted page (a crop: the text
                    inside its box; vagent/memory/pdf_text.py), no precompute. `old: pdf_text` is the shorthand.
                    Same restrictions as ocr.
  text_in_budget    (2026-10-19; with rewrite: batched and old: *_text) the replacement text is charged to the
                    SAME budget as the images. Every history item is an image, its text, or dropped; when the
                    held images + held texts exceed the budget, one batch walks the items lowest value first
                    (the `select` order) and moves each one level down - image -> text, text -> dropped
                    (placeholder) - until the total is at low_water x budget. States only move down and only
                    at eviction batches, so the prefix cache stays valid between them. Since 2026-10-27 a dropped
                    item keeps costing its placeholder's tokens (paper §3.1; same as the training allocator). Text tokens are counted
                    with `text_tokenizer` (the model's HF tokenizer; "approx" = characters / 3.5, tests only).

Harness v2 options (2026-10-21; all off by default, so earlier configs give the same prompts). From the paired loss
analysis of the method vs full history: document losses were the agent re-viewing pages it had already read until
max_steps, after they had turned into text; AndroTMem losses were the final FINISH step after most screens were
dropped outright.
  protect_recent    (text_in_budget) an eviction batch never moves the images of the last N history observations
                    (an image viewed 2-4 calls ago was turned to text in XL 000670); later batches may.
  thin_text         (text_in_budget) an image whose text costs < thin_text x its image tokens (charts, scans: the
                    text keeps little of it) is moved down only after every other image; 0 = off.
  min_text_chars    (text_in_budget) one more level before dropped: the first N characters of the text (screen /
                    page identity), so a screen is not lost entirely: image -> text -> short text -> dropped.
  progress_note     once anything has been evicted, a line before the current observation lists the document pages
                    viewed so far and how each is held now (image / text / gone), with a hint that pages can be
                    viewed again; registered as a memory segment. Documents only (page meta); nothing for GUI.

Method v3 options (2026-10-23; off by default). Remaining losses vs full history: at the forced final answer the
method's agent answered "Not answerable" because the page it had cropped over and over was text by then (documents);
on AndroTMem it missed the final FINISH because the screens showing the task was done had been dropped.
  final_restore     (text_in_budget) at the forced final-answer call (env.final_answer_prompt), the N history images
                    of the most-viewed pages (views + crops; full page first, then its newest crops) that are not
                    images any more are put back as images, outside the budget. One call, then the episode ends.
  action_log        (GUI) before the current screenshot, a list of the agent's own earlier actions with what they hit:
                    tap targets are named from the UI XML of that screen at the tapped point (no model call), typed
                    text and opened apps verbatim; the last N actions. Registered as a memory segment.

Method v7 option (2026-10-26; off by default). On the v3 document dev sets every task lost to full history had the
text of an evidence page dropped to a placeholder (MMLB 1059, XL 000314, LongDocURL 4055915) or finished early right
after such a drop; losses only occur in the lowest rung, never in image -> text.
  keep_cropped      (text_in_budget, documents) a page the agent has cropped at least once is evidence by the agent's
                    own choice: its full-page text is never dropped to a placeholder (it may still move to the short
                    text with min_text_chars). The crops of that page are not protected. The budget is then soft:
                    a batch ends when nothing else can move down.

Reference option (2026-10-28, v10):
  full_text         Full+T: every history screenshot / page stays an image AND its verbatim text (old: xml_text /
                    pdf_text, same note as the ladder's text rung) is placed right after it. No budget, no eviction;
                    the reference the paper's main table calls Full+T (the text ladder can never show more than this).
                    Needs old: *_text; cannot be combined with a budget, keep_last, links or text_in_budget.
Text segments are registered (kind obs_text, step of the screen; the oracle block as kind memory), so the
ledger credits them (hist_text_obs / memory_injected) and expected_contents() stays exact.
"""
from __future__ import annotations

import threading

from vagent.core.types import Kind, Segment
from vagent.memory.history_images import PLACEHOLDER, HistoryImagesPolicy, gold_pos_of, resolve_link_source
from vagent.memory.xml_text import coverage_detail, distill, read_xml

XML_NOTE = "[earlier screen (step {step}), on-screen text:\n{text}]"
PDF_NOTE = "[earlier image of {where} (step {step}), its text layer:\n{text}]"
XML_SHORT = "[earlier screen (step {step}), first text:\n{text}]"
PDF_SHORT = "[earlier image of {where} (step {step}), start of its text layer:\n{text}]"
PROGRESS_HEAD = "[pages viewed so far"
ALOG_HEAD = "[your actions so far (oldest first)"
TAP_ACTIONS = ("tap", "click", "long_press", "long_click", "double_tap")
STATE_HEAD = "[task memory: text of earlier screens that later steps still need]"
STATE_ITEM = "- screen {n}:\n{text}"
RELATIONS = ("context_use", "entity_binding")


class HistoryTextPolicy(HistoryImagesPolicy):
    name = "hist_text"
    _tokenizers: dict = {}   # text_in_budget: one HF tokenizer per name, shared by all episodes

    def __init__(self, env=None, old: str = "drop", convert: str = "none", coverage_min: float | None = None,
                 w_text: float = 0.0, xml_max_chars: int = 1000, oracle_state: bool = False,
                 state_relations: list | tuple = RELATIONS, state_max_chars: int = 4000,
                 text_source: str = "xml", ocr: dict | None = None, text_in_budget: bool = False,
                 text_tokenizer: str = "Qwen/Qwen3-VL-8B-Instruct", protect_recent: int = 0,
                 thin_text: float = 0.0, min_text_chars: int = 0, progress_note: bool = False,
                 final_restore: int = 0, action_log: int = 0, keep_cropped: bool = False, full_text: bool = False,
                 **cfg):
        if old == "ocr_text":           # shorthand: verbatim screen text, from the screenshot (OCR)
            old, text_source = "xml_text", "ocr"
        if old == "pdf_text":           # shorthand: verbatim page text, from the PDF text layer
            old, text_source = "xml_text", "pdf"
        if text_source not in ("xml", "ocr", "pdf"):
            raise ValueError(f"hist_text.text_source must be xml|ocr|pdf, got {text_source!r}")
        self.xml = old == "xml_text"    # "verbatim screen text replaces the image" (source: text_source)
        self.text_source = text_source
        super().__init__(env=env, old="summary" if self.xml else old, **cfg)
        if text_source == "ocr":
            if not self.xml:
                raise ValueError("hist_text.text_source: ocr needs old: xml_text (or old: ocr_text)")
            if convert != "none" or float(w_text) > 0 or oracle_state:
                raise ValueError("hist_text.text_source: ocr cannot be combined with convert / w_text / oracle_state "
                                 "(they read the XML)")
            if not (ocr or {}).get("dir"):
                raise ValueError("hist_text.text_source: ocr needs ocr.dir (experiments/ocr_precompute.py)")
            from vagent.memory.ocr_text import OcrStore
            self.ocr_cfg = {"min_score": 0.5, **(ocr or {})}
            self.ocr_store = OcrStore(self.ocr_cfg["dir"])
        else:
            if ocr:
                raise ValueError("hist_text.ocr is only used with text_source: ocr")
            if text_source == "pdf":
                if not self.xml:
                    raise ValueError("hist_text.text_source: pdf needs old: xml_text (or old: pdf_text)")
                if convert != "none" or float(w_text) > 0 or oracle_state:
                    raise ValueError("hist_text.text_source: pdf cannot be combined with convert / w_text / "
                                     "oracle_state (they read the XML)")
            self.ocr_cfg, self.ocr_store = None, None
        if convert not in ("none", "coverage"):
            raise ValueError(f"hist_text.convert must be none|coverage, got {convert!r}")
        if convert == "coverage":
            if not self.xml:
                raise ValueError("hist_text.convert: coverage needs old: xml_text")
            if self.rewrite != "batched":
                raise ValueError("hist_text.convert: coverage needs rewrite: batched (an int budget)")
            if coverage_min is None or not 0 <= float(coverage_min) <= 1:
                raise ValueError("hist_text.convert: coverage needs coverage_min in [0, 1]")
        if float(w_text) < 0:
            raise ValueError("hist_text.w_text must be >= 0")
        if float(w_text) > 0 and not (self.xml and self.select == "value"):
            raise ValueError("hist_text.w_text > 0 needs select: value and old: xml_text "
                             "(lowering a screen's value only makes sense if its text survives eviction)")
        if int(xml_max_chars) < 50:
            raise ValueError("hist_text.xml_max_chars must be >= 50")
        self.text_in_budget = bool(text_in_budget)
        if self.text_in_budget:
            if not self.xml or self.rewrite != "batched":
                raise ValueError("hist_text.text_in_budget needs old: *_text and rewrite: batched")
            if convert != "none":
                raise ValueError("hist_text.text_in_budget cannot be combined with convert")
        if (int(protect_recent) or float(thin_text) or int(min_text_chars)) and not self.text_in_budget:
            raise ValueError("hist_text.protect_recent / thin_text / min_text_chars need text_in_budget")
        if int(min_text_chars) and int(min_text_chars) < 20:
            raise ValueError("hist_text.min_text_chars must be 0 or >= 20")
        if progress_note and self.budget is None:
            raise ValueError("hist_text.progress_note needs a budget")
        if int(final_restore) and not self.text_in_budget:
            raise ValueError("hist_text.final_restore needs text_in_budget")
        if keep_cropped and not self.text_in_budget:
            raise ValueError("hist_text.keep_cropped needs text_in_budget")
        self.full_text = bool(full_text)
        if self.full_text:
            if not self.xml:
                raise ValueError("hist_text.full_text needs old: xml_text / pdf_text / ocr_text (the text source)")
            if self.budget is not None or self.keep_last is not None or self.links is not None or self.text_in_budget:
                raise ValueError("hist_text.full_text is the Full+T reference: no budget, keep_last, links or text_in_budget")
        self.n_full_text = 0                      # full_text: text notes placed next to kept images so far
        self.keep_cropped = bool(keep_cropped)
        self.n_kept_cropped = 0                  # keep_cropped: text drops refused so far (one per item per sweep)
        if int(final_restore) < 0 or int(action_log) < 0:
            raise ValueError("hist_text.final_restore / action_log must be >= 0")
        self.final_restore, self.action_log = int(final_restore), int(action_log)
        self._final_mode = False                 # final_restore: the forced final call; no eviction from now on
        self.n_final_restored = 0
        self._alog_segs: dict[str, Segment] = {}
        self._alog_current: str | None = None
        self.n_action_log_steps = 0
        self.protect_recent, self.thin_text = int(protect_recent), float(thin_text)
        self.min_text_chars, self.progress_note = int(min_text_chars), bool(progress_note)
        self._shorts: dict[str, Segment] = {}   # image segment id -> its short text segment
        self._has_short: set[str] = set()        # image paths whose ladder ends with the short text
        self._prog_segs: dict[str, Segment] = {}
        self._prog_current: str | None = None
        self.n_protected = self.n_thin_deferred = 0
        self.n_progress_steps = 0
        self.text_tokenizer = text_tokenizer
        self._ttok_cache: dict[str, int] = {}   # image path -> tokens of its replacement text (0: none)
        self._as_text: set[str] = set()         # text_in_budget: image paths shown as their text
        self._level: dict[str, int] = {}        # text_in_budget: path in _as_text -> index into its _ladder()
        self._dropped: set[str] = set()         # text_in_budget: image paths dropped (text evicted too)
        self.n_text_dropped = 0
        self.n_downgraded = 0
        self.convert = convert
        self.coverage_min = None if coverage_min is None else float(coverage_min)
        self.w_text = float(w_text)
        self.xml_max_chars = int(xml_max_chars)
        self.oracle_state = bool(oracle_state)
        self.state_relations = tuple(state_relations)
        self.state_max_chars = int(state_max_chars)
        self.implicit_evict_reason = self.implicit_evict_reason.replace(
            ",summary,", f",{text_source}_text," if self.xml else ",summary,") + \
            f"+text(convert={convert},cov>={coverage_min},w_text={w_text},oracle_state={self.oracle_state}" + \
            (",in_budget)" if self.text_in_budget else ")")
        self._tlock = threading.Lock()   # own lock: _summary() runs while the parent holds self._lock
        self._cov: dict[str, dict] = {}   # image segment id -> coverage detail (+ "has_text")
        self._xml_missing: set[str] = set()
        self._forced: set[str] = set()    # convert=coverage: image paths turned into text on leaving
        self.n_xml_text = 0
        self.xml_text_chars = 0
        self._state_segs: dict[str, Segment] = {}
        self._state_current: str | None = None
        self.n_state_steps = 0
        self.state_chars_last = 0

    # ---- XML of a screen -----------------------------------------------------------------------
    @property
    def needs_aux_llm(self) -> bool:
        return False if self.xml else super().needs_aux_llm

    def _gold_step(self, pos: int | None) -> dict | None:
        steps = getattr(self.env, "steps", None) or []
        return steps[pos] if pos is not None and 0 <= pos < len(steps) else None

    def _xml_root(self):
        return getattr(self.env, "xml_root", None) or getattr(self.env, "image_root", None)

    def _xml_of(self, seg: Segment) -> str | None:
        st = self._gold_step(gold_pos_of(seg.meta or {}, self._index_of()))
        return read_xml(st.get("image_xml"), self._xml_root()) if st else None

    def _coverage(self, seg: Segment) -> dict:
        if seg.id not in self._cov:
            xml = self._xml_of(seg)
            d = coverage_detail(xml)
            d["has_text"] = bool(xml) and bool(distill(xml, max_chars=self.xml_max_chars).text)
            d["has_xml"] = bool(xml)
            self._cov[seg.id] = d
        return self._cov[seg.id]

    def _ocr_summary(self, seg: Segment) -> Segment | None:
        """text_source: ocr - the OCR text of the screenshot, same template as the XML text. None -> placeholder."""
        from vagent.memory.ocr_text import ocr_distill
        gp = gold_pos_of(seg.meta or {}, self._index_of())
        task_id = getattr(self.env, "task_id", None)
        if task_id is None or gp is None:
            raise ValueError(f"hist_text (ocr): screenshot {seg.id} has no task / gold position")
        lines = self.ocr_store.lines(task_id, gp, seg.image_path)
        d = ocr_distill(lines or [], max_chars=self.xml_max_chars, min_score=float(self.ocr_cfg["min_score"]))
        if not d.text:
            with self._tlock:
                self._xml_missing.add(seg.id)
            return None
        mem = Segment(id=f"{seg.id}@ocr", kind=Kind.OBS_TEXT, step=seg.step,
                      text=XML_NOTE.format(step=seg.step, text=d.text),
                      meta={"ocr_text_of": seg.id, "n_chars": d.n_chars, "n_lines": d.n_nodes,
                            "truncated": d.truncated, "gold_pos": (seg.meta or {}).get("gold_pos")})
        self.env.registry.register(mem)
        with self._tlock:
            self._summaries[seg.id] = mem
            self.n_xml_text += 1
            self.xml_text_chars += d.n_chars
        self.record_op("compress", [seg.id], new_ids=[mem.id], reason="verbatim screen text from OCR (no model call)")
        return mem

    def _pdf_summary(self, seg: Segment) -> Segment | None:
        """text_source: pdf - the PDF text layer of the page (or of the crop's box). None -> placeholder."""
        from vagent.memory.pdf_text import page_raw_text, text_distill
        m = seg.meta or {}
        doc = (getattr(self.env, "docs", None) or {}).get(m.get("doc_id"))
        page = m.get("page")
        if doc is None or page is None:
            raise ValueError(f"hist_text (pdf): image {seg.id} is not a document page (meta {m})")
        d = text_distill(page_raw_text(doc, int(page), m.get("crop")), max_chars=self.xml_max_chars)
        if not d.text:
            with self._tlock:
                self._xml_missing.add(seg.id)
            return None
        where = f"{m['doc_id']} page {page}" + (" (crop)" if m.get("crop") is not None else "")
        mem = Segment(id=f"{seg.id}@pdf", kind=Kind.OBS_TEXT, step=seg.step,
                      text=PDF_NOTE.format(where=where, step=seg.step, text=d.text),
                      meta={"pdf_text_of": seg.id, "n_chars": d.n_chars, "n_lines": d.n_nodes,
                            "truncated": d.truncated, "page": page})
        self.env.registry.register(mem)
        with self._tlock:
            self._summaries[seg.id] = mem
            self.n_xml_text += 1
            self.xml_text_chars += d.n_chars
        self.record_op("compress", [seg.id], new_ids=[mem.id], reason="verbatim page text from the PDF text layer")
        return mem

    def _summary(self, seg: Segment) -> Segment | None:
        """old: xml_text - the verbatim text of the screen (registered once). None -> placeholder."""
        if not self.xml:
            return super()._summary(seg)
        with self._tlock:
            if seg.id in self._summaries:
                return self._summaries[seg.id]
            if seg.id in self._xml_missing:
                return None
        if self.text_source == "ocr":
            return self._ocr_summary(seg)
        if self.text_source == "pdf":
            return self._pdf_summary(seg)
        xml = self._xml_of(seg)
        d = distill(xml, max_chars=self.xml_max_chars)
        if not d.text:
            with self._tlock:
                self._xml_missing.add(seg.id)
            return None
        cov = self._coverage(seg)["coverage"]
        mem = Segment(id=f"{seg.id}@xml", kind=Kind.OBS_TEXT, step=seg.step,
                      text=XML_NOTE.format(step=seg.step, text=d.text),
                      meta={"xml_text_of": seg.id, "coverage": round(cov, 3), "n_chars": d.n_chars,
                            "truncated": d.truncated, "gold_pos": (seg.meta or {}).get("gold_pos")})
        self.env.registry.register(mem)
        with self._tlock:
            self._summaries[seg.id] = mem
            self.n_xml_text += 1
            self.xml_text_chars += d.n_chars
        self.record_op("compress", [seg.id], new_ids=[mem.id], reason="verbatim screen text from UI XML (no model call)")
        return mem

    # ---- a': text-heavy screens become text on leaving ------------------------------------------
    def _is_forced(self, path: str | None, by_path: dict) -> bool:
        if self.convert != "coverage" or path is None:
            return False
        seg = by_path.get(path)
        if seg is None or (seg.meta or {}).get("page") is not None:
            return False
        d = self._coverage(seg)
        return d["has_text"] and d["coverage"] >= self.coverage_min

    # ---- text_in_budget: images and their texts share one budget --------------------------------
    def _count_text(self, text: str) -> int:
        if self.text_tokenizer == "approx":
            return int(len(text) / 3.5) + 1
        tok = HistoryTextPolicy._tokenizers.get(self.text_tokenizer)
        if tok is None:
            from transformers import AutoTokenizer
            tok = HistoryTextPolicy._tokenizers.setdefault(self.text_tokenizer,
                                                           AutoTokenizer.from_pretrained(self.text_tokenizer, trust_remote_code=True))
        return len(tok(text, add_special_tokens=False).input_ids)

    def _placeholder_tokens(self) -> int:
        """text_in_budget: a dropped image still costs its placeholder (2026-10-27; paper §3.1 "placeholders are
        nonzero-cost", and the offline allocator_v1 of the training states charges the same)."""
        if getattr(self, "_ph_tokens", None) is None:
            self._ph_tokens = self._count_text(PLACEHOLDER)
        return self._ph_tokens

    def _text_tokens(self, path: str, by_path: dict) -> int:
        if path not in self._ttok_cache:
            seg = by_path.get(path)
            mem = self._summary(seg) if seg is not None else None
            self._ttok_cache[path] = self._count_text(mem.text) if mem is not None else 0
        return self._ttok_cache[path]

    def _ladder(self, path: str, by_path: dict) -> list[int]:
        """text_in_budget: costs of the levels an evicted image passes through, richest first, before it is
        dropped. Here its text (none if it has no text), then with min_text_chars its short text. Subclasses add
        richer levels in front (hist_text_thumb: text + thumbnail)."""
        tc = self._text_tokens(path, by_path)
        if tc <= 0:
            return []
        if self.min_text_chars:
            sc = self._short_tokens(path, by_path)
            if 0 < sc < tc:
                self._has_short.add(path)
                return [tc, sc]
        return [tc]

    def _distilled(self, seg: Segment, max_chars: int) -> str:
        """The distilled text of an image (same source as _summary), capped at max_chars."""
        if self.text_source == "pdf":
            from vagent.memory.pdf_text import page_raw_text, text_distill
            m = seg.meta or {}
            doc = (getattr(self.env, "docs", None) or {}).get(m.get("doc_id"))
            return text_distill(page_raw_text(doc, int(m["page"]), m.get("crop")), max_chars=max_chars).text
        if self.text_source == "ocr":
            from vagent.memory.ocr_text import ocr_distill
            lines = self.ocr_store.lines(getattr(self.env, "task_id", None),
                                         gold_pos_of(seg.meta or {}, self._index_of()), seg.image_path)
            return ocr_distill(lines or [], max_chars=max_chars, min_score=float(self.ocr_cfg["min_score"])).text
        return distill(self._xml_of(seg), max_chars=max_chars).text

    def _short(self, seg: Segment) -> Segment | None:
        """min_text_chars: the first characters of the image's text, registered once. None if it has no text."""
        with self._tlock:
            if seg.id in self._shorts:
                return self._shorts[seg.id]
        if self._summary(seg) is None:
            return None
        body = self._distilled(seg, self.min_text_chars)
        if not body:
            return None
        m = seg.meta or {}
        if self.text_source == "pdf":
            where = f"{m['doc_id']} page {m['page']}" + (" (crop)" if m.get("crop") is not None else "")
            text = PDF_SHORT.format(where=where, step=seg.step, text=body)
        else:
            text = XML_SHORT.format(step=seg.step, text=body)
        mem = Segment(id=f"{seg.id}@short", kind=Kind.OBS_TEXT, step=seg.step, text=text,
                      meta={"short_text_of": seg.id, "n_chars": len(body), **({"page": m["page"]} if "page" in m else {})})
        self.env.registry.register(mem)
        with self._tlock:
            self._shorts[seg.id] = mem
        self.record_op("compress", [seg.id], new_ids=[mem.id], reason=f"first {self.min_text_chars} characters of its text")
        return mem

    def _short_tokens(self, path: str, by_path: dict) -> int:
        key = f"short:{path}"
        if key not in self._ttok_cache:
            seg = by_path.get(path)
            mem = self._short(seg) if seg is not None else None
            self._ttok_cache[key] = self._count_text(mem.text) if mem is not None else 0
        return self._ttok_cache[key]

    def _text_for(self, seg: Segment) -> Segment:
        p = seg.image_path
        if p in self._has_short and p in self._level and seg.id in self._shorts:
            lad = self._ladder(p, self._segments_by_path())
            if self._level[p] == len(lad) - 1:
                return self._shorts[seg.id]
        return super()._text_for(seg)

    def _text_segments(self) -> list:
        return super()._text_segments() + list(self._shorts.values())

    def _batched_keep_shared(self, items: list, path_of: dict, budget: int, scores: dict) -> tuple[set, int]:
        by_path = self._segments_by_path()
        with self._lock:
            for key, _t in items:
                p = path_of[key]
                if p is not None and p not in self._seen:
                    self._seen.add(p)
                    self._held.add(p)
            ph = self._placeholder_tokens()
            ent = []   # (index, key, path, "img" | "txt" | "gone", cost)
            for i, (key, t) in enumerate(items):
                p = path_of[key]
                if p in self._held:
                    ent.append((i, key, p, "img", t))
                elif p in self._as_text:
                    ent.append((i, key, p, "txt", self._ladder(p, by_path)[self._level[p]]))
                elif p in self._dropped:
                    ent.append((i, key, p, "gone", ph))   # the placeholder is not free; it cannot move further
            total = sum(e[4] for e in ent)
            evicted, text_gone = 0, []
            pinned: set = set()
            if self.keep_cropped:   # full pages the agent cropped: their text never drops
                cropped = {(m.get("doc_id"), m.get("page")) for sg in by_path.values()
                           for m in [sg.meta or {}] if m.get("crop") is not None and m.get("page") is not None}
                for _i, _key, p, _s, _c in ent:
                    m = (by_path[p].meta or {}) if p in by_path else {}
                    if m.get("crop") is None and m.get("page") is not None and \
                            (m.get("doc_id"), m.get("page")) in cropped:
                        pinned.add(p)
            if total > budget and not self._final_mode:
                target = self.low_water * budget
                if self.select == "value":
                    order = sorted(ent, key=lambda e: (scores.get(e[1], 0.0), e[0]))  # lowest value first
                else:
                    order = sorted(ent, key=lambda e: e[0])                           # oldest first
                if self.protect_recent:   # the last N history observations keep their images in this batch
                    recent = set(sorted({k[0] for k, _t in items})[-self.protect_recent:])
                    keep = [e for e in order if e[3] == "img" and e[1][0] in recent]
                    self.n_protected += len(keep)
                    order = [e for e in order if not (e[3] == "img" and e[1][0] in recent)]
                if self.thin_text:        # images whose text keeps little of them go last
                    def thin(e):
                        if e[3] != "img":
                            return False
                        return self._text_tokens(e[2], by_path) < self.thin_text * e[4]
                    n_thin = sum(1 for e in order if thin(e))
                    self.n_thin_deferred += n_thin
                    order = [e for e in order if not thin(e)] + [e for e in order if thin(e)]
                state = {e[2]: (e[3], e[4]) for e in order}
                while total > target:   # sweeps, lowest value first, one level down per item per sweep
                    moved = False
                    for _i, _key, p, _s, _c in order:
                        if total <= target:
                            break
                        st, cost = state[p]
                        if st == "img":
                            self._held.discard(p)
                            evicted += 1
                            lad = self._ladder(p, by_path)
                            if lad:
                                self._as_text.add(p)
                                self._level[p] = 0
                                state[p] = ("txt", lad[0])
                                total -= cost - lad[0]
                            else:   # no text for it: dropped right away (to its placeholder)
                                self._dropped.add(p)
                                state[p] = ("gone", ph)
                                total -= cost - ph
                            moved = True
                        elif st == "txt" and self._level[p] + 1 < len(lad := self._ladder(p, by_path)):
                            self._level[p] += 1   # one level down (e.g. text + thumbnail -> text)
                            state[p] = ("txt", lad[self._level[p]])
                            total -= cost - lad[self._level[p]]
                            self.n_downgraded += 1
                            moved = True
                        elif st == "txt" and p in pinned:
                            self.n_kept_cropped += 1   # keep_cropped: stays at its lowest text level
                        elif st == "txt":
                            self._as_text.discard(p)
                            self._level.pop(p, None)
                            self._dropped.add(p)
                            state[p] = ("gone", ph)
                            self.n_text_dropped += 1
                            mem = self._summaries.get(by_path[p].id) if p in by_path else None
                            if mem is not None:
                                text_gone.append(mem.id)
                            total -= cost - ph
                            moved = True
                    if not moved:
                        break
            kept = {key for key, _t in items if path_of[key] in self._held}
        if text_gone:
            self.record_op("evict", text_gone, reason="text_in_budget: lowest-value text over budget")
        return kept, evicted

    def _gone_action(self, path, gone):
        return "drop" if (self.text_in_budget and path in self._dropped) else gone

    def _batched_keep(self, items: list, path_of: dict, budget: int, scores: dict) -> tuple[set, int]:
        if self.text_in_budget:
            return self._batched_keep_shared(items, path_of, budget, scores)
        if self.convert == "coverage":
            by_path = self._segments_by_path()
            new = [path_of[k] for k, _t in items
                   if path_of[k] is not None and path_of[k] not in self._seen and self._is_forced(path_of[k], by_path)]
            if new:
                with self._lock:  # seen but never admitted: never held, so always replaced by its text
                    self._seen.update(new)
                with self._tlock:
                    self._forced.update(new)
        return super()._batched_keep(items, path_of, budget, scores)

    # ---- soft version: value term ----------------------------------------------------------------
    def _online_values(self, items: list, path_of: dict, by_path: dict) -> dict:
        scores = super()._online_values(items, path_of, by_path)
        if self.w_text > 0:
            for key, _t in items:
                seg = by_path.get(path_of[key])
                if seg is None or (seg.meta or {}).get("page") is not None:
                    continue  # re-acquirable (doc page): the existing term already applies
                d = self._coverage(seg)
                if d["has_text"]:
                    scores[key] -= self.w_text * d["coverage"]
        return scores

    # ---- oracle state (analysis only) ------------------------------------------------------------
    def _oracle_state_text(self) -> str:
        env = self.env
        steps = getattr(env, "steps", None) or []
        cur = getattr(env, "cursor", None)
        if cur is None or not steps:
            return ""
        index_of = self._index_of()
        need: dict[int, int] = {}
        for pos in range(cur, len(steps)):
            for ln in ((steps[pos].get("extra_info") or {}).get("links") or []):
                rel = ln.get("relation") if isinstance(ln, dict) else None
                if rel not in self.state_relations:
                    continue
                src = resolve_link_source(ln, index_of)
                if src is not None and src < cur:
                    need.setdefault(src, pos)
        parts, used = [], len(STATE_HEAD)
        for src in sorted(need, key=lambda s: (need[s], s)):
            d = distill(read_xml(steps[src].get("image_xml"), self._xml_root()), max_chars=self.xml_max_chars)
            if not d.text:
                continue
            item = STATE_ITEM.format(n=src + 1, text=d.text)
            if used + 1 + len(item) > self.state_max_chars:
                break
            parts.append(item)
            used += 1 + len(item)
        return "\n".join([STATE_HEAD] + parts) if parts else ""

    def _state_seg(self, text: str) -> Segment:
        with self._tlock:
            seg = self._state_segs.get(text)
            if seg is None:
                seg = Segment(id=f"{self.env.episode_id}/oracle_state{len(self._state_segs) + 1:04d}",
                              kind=Kind.MEMORY, step=getattr(self.env, "step_idx", 0), text=text,
                              meta={"oracle_state": True})
                self._state_segs[text] = seg
                new = True
            else:
                new = False
        if new:
            self.env.registry.register(seg)
        return seg

    def _progress_text(self) -> str:
        """progress_note: document pages viewed so far and how each is held now; "" before any eviction."""
        if not (self._as_text or self._dropped or self._omitted):
            return ""
        by_doc: dict = {}
        for seg in self._segments_by_path().values():
            m = seg.meta or {}
            if m.get("page") is None or m.get("crop") is not None or (m.keys() & {"thumb_of", "downscaled_from",
                                                                                  "recalled_from"}):
                continue
            p = seg.image_path
            # not yet admitted (the current observation) or held: shown as an image
            st = ("text" if p in self._as_text else
                  "gone" if (p in self._dropped or (p in self._seen and p not in self._held)) else "image")
            pages = by_doc.setdefault(m.get("doc_id"), {})
            rank = {"image": 0, "text": 1, "gone": 2}
            if int(m["page"]) not in pages or rank[st] < rank[pages[int(m["page"])]]:
                pages[int(m["page"])] = st

        def spans(ps):
            ps, out, i = sorted(ps), [], 0
            while i < len(ps):
                j = i
                while j + 1 < len(ps) and ps[j + 1] == ps[j] + 1:
                    j += 1
                out.append(str(ps[i]) if i == j else f"{ps[i]}-{ps[j]}")
                i = j + 1
            return ", ".join(out)
        parts = []
        multi = len(by_doc) > 1
        for doc, pages in by_doc.items():
            held = [f"{name}: {spans([p for p, s in pages.items() if s == st])}"
                    for st, name in (("image", "as images"), ("text", "as text"), ("gone", "no longer shown"))
                    if any(s == st for s in pages.values())]
            parts.append((f"{doc} " if multi else "") + f"pages {spans(pages)} ({'; '.join(held)})")
        if not parts:
            return ""
        return (PROGRESS_HEAD + ": " + "; ".join(parts) + ". Pages already checked need not be read again; "
                "any page can be viewed again with view_pages if you need it.]")

    def _add_progress(self, out):
        out, self._prog_current = self._insert_note(out, self._progress_text(), self._prog_segs, "progress",
                                                    "progress_note")
        if self._prog_current:
            self.n_progress_steps += 1
        return out

    def _insert_note(self, out, text, segs: dict, name: str, flag: str):
        """Put `text` (a memory segment, registered once per distinct text) before the first image of the current
        observation. Returns (view, segment id or None)."""
        from openhands.sdk import ImageContent, TextContent
        events = list(out.events)
        cur = None
        for i in range(len(events) - 1, -1, -1):
            content, _ = self._content_of(events[i])
            if content and any(isinstance(c, ImageContent) for c in content):
                cur = i
                break
        if not text or cur is None:
            return out, None
        with self._tlock:
            seg = segs.get(text)
            new = seg is None
            if new:
                seg = Segment(id=f"{self.env.episode_id}/{name}{len(segs) + 1:04d}", kind=Kind.MEMORY,
                              step=getattr(self.env, "step_idx", 0), text=text, meta={flag: True})
                segs[text] = seg
        if new:
            self.env.registry.register(seg)
        content, kind = self._content_of(events[cur])
        at = next(j for j, c in enumerate(content) if isinstance(c, ImageContent))
        events[cur] = self._with_content(events[cur], kind, content[:at] + [TextContent(text=text)] + content[at:])
        return out.model_copy(update={"events": events}), seg.id

    # ---- final_restore -----------------------------------------------------------------------------
    def _is_final_call(self, view) -> bool:
        prompt = getattr(self.env, "final_answer_prompt", None)
        if not prompt or not view.events:
            return False
        msg = getattr(view.events[-1], "llm_message", None)
        if msg is None or getattr(msg, "role", None) != "user":
            return False
        content = msg.content if isinstance(msg.content, list) else []
        return any(getattr(c, "text", None) == prompt for c in content)

    def _restore_for_final(self) -> None:
        """Put the history images of the most-viewed pages back (see final_restore)."""
        by_path = self._segments_by_path()
        derived = {"thumb_of", "downscaled_from", "recalled_from"}
        pages = {p: (m.get("doc_id"), m.get("page")) for p, seg in by_path.items()
                 if (m := seg.meta or {}).get("page") is not None and not (m.keys() & derived)}
        count: dict = {}
        for key in pages.values():
            count[key] = count.get(key, 0) + 1
        with self._lock:
            cands = [p for p in pages if p in self._seen and p not in self._held]
            cands.sort(key=lambda p: (-count[pages[p]], (by_path[p].meta or {}).get("crop") is not None,
                                      -(by_path[p].step or 0)))
            back = cands[:self.final_restore]
            for p in back:
                self._held.add(p)
                self._as_text.discard(p)
                self._level.pop(p, None)
                self._dropped.discard(p)
                self._omitted.discard(by_path[p].id)
            self._final_mode = True
            self.n_final_restored += len(back)
        if back:
            self.record_op("retrieve", [by_path[p].id for p in back],
                           reason="final_restore: most-viewed pages back as images for the forced final answer")

    # ---- action_log (GUI) --------------------------------------------------------------------------
    def _label_at(self, pos: int | None, x, y) -> str:
        """Name of the UI element at pixel (x, y) of gold screen `pos`: the smallest visible node containing the
        point that has (or contains) text or a description. "" if none."""
        from vagent.memory.xml_text import parse_nodes, screen_size
        st = self._gold_step(pos)
        try:
            x, y = float(x), float(y)
        except (TypeError, ValueError):
            return ""
        nodes = parse_nodes(read_xml(st.get("image_xml"), self._xml_root())) if st else []
        if not nodes:
            return ""
        W, H = screen_size(nodes)
        label = lambda n: n.text or n.desc
        area = lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        hit = sorted((n for n in nodes if n.box[0] <= x <= n.box[2] and n.box[1] <= y <= n.box[3]
                      and str(n.attrs.get("visible-to-user", "true")).lower() != "false"), key=lambda n: area(n.box))
        for n in hit:
            if W and H and area(n.box) > 0.25 * W * H:
                break   # a container: whatever text it holds does not name the target
            if label(n):
                return label(n)[:40]
            inner = [m for m in nodes if label(m) and m.box[0] >= n.box[0] and m.box[1] >= n.box[1]
                     and m.box[2] <= n.box[2] and m.box[3] <= n.box[3]]
            if inner:
                return " ".join(label(m) for m in inner[:2])[:40]
        return ""

    def _describe_action(self, rec: dict, pos_of: dict) -> str:
        a = rec.get("raw_action") or {}
        name = str(a.get("action") or "").strip()
        low = name.lower()
        value = str(a.get("value") or "")[:60]
        if low == "error":
            return "(no valid action)"
        if low in TAP_ACTIONS:
            pix = (rec.get("prediction") or {}).get("action") or {}
            lab = self._label_at(pos_of.get(str(rec.get("step_index"))), pix.get("x"), pix.get("y"))
            return f'{name} "{lab}"' if lab else f"{name} at ({a.get('x')}, {a.get('y')})"
        if low in ("text", "type", "input"):
            return f'type "{value}"'
        if low == "open_app":
            return f'open app "{value}"'
        if low.startswith("swipe") or low == "scroll":
            return f"{name} {a.get('direction') or ''}".strip()
        return f'{name} "{value}"' if value else name

    def _action_log_text(self) -> str:
        recs = [r for r in (getattr(self.env, "records", None) or [])
                if str((r.get("raw_action") or {}).get("action", "AUTO_PASS")) != "AUTO_PASS"]
        if not recs:
            return ""
        pos_of = {str(st.get("step_index")): i for i, st in enumerate(getattr(self.env, "steps", None) or [])}
        lines = [f"{n}. {self._describe_action(r, pos_of)}" for n, r in enumerate(recs, 1)][-self.action_log:]
        return ALOG_HEAD + ":\n" + "\n".join(lines) + "]"

    def _add_action_log(self, out):
        out, self._alog_current = self._insert_note(out, self._action_log_text(), self._alog_segs, "actionlog",
                                                    "action_log")
        if self._alog_current:
            self.n_action_log_steps += 1
        return out

    def filter_view(self, view):
        if self.final_restore and not self._final_mode and self._is_final_call(view):
            self._restore_for_final()
        out = self._filter_view_state(view)
        if self.full_text:
            out = self._add_full_text(out)
        if self.progress_note:
            out = self._add_progress(out)
        return self._add_action_log(out) if self.action_log else out

    def _add_full_text(self, out):
        """full_text (Full+T): after every history image that is still in the prompt (not the current observation),
        its verbatim text note; the emitted text segments count as in the prompt for expected_contents."""
        from openhands.sdk import ImageContent, TextContent
        from vagent.memory.history_images import _url_path
        events = list(out.events)
        img_events = [i for i, ev in enumerate(events)
                      if any(isinstance(c, ImageContent) for c in (self._content_of(ev)[0] or []))]
        if len(img_events) < 2:
            return out
        by_path = self._segments_by_path()
        emitted, changed = set(), False
        for i in img_events[:-1]:
            content, kind = self._content_of(events[i])
            new = []
            for c in content:
                if not isinstance(c, ImageContent):
                    new.append(c)
                    continue
                for u in c.image_urls:
                    new.append(ImageContent(image_urls=[u]))
                    sg = by_path.get(_url_path(u) or "")
                    if sg is None or (sg.meta or {}).keys() & {"thumb_of", "downscaled_from", "recalled_from"}:
                        continue
                    mem = self._summary(sg)
                    if mem is not None:
                        new.append(TextContent(text=mem.text))
                        emitted.add(mem.id)
                        changed = True
            if changed:
                events[i] = self._with_content(events[i], kind, new)
        if not changed:
            return out
        with self._lock:
            self._summaries_in_prompt = set(self._summaries_in_prompt) | emitted
        with self._tlock:
            self.n_full_text = len(emitted)
        return self._finish(out.model_copy(update={"events": events}), events)

    def _filter_view_state(self, view):
        out = super().filter_view(view)
        if not self.oracle_state:
            return out
        from openhands.sdk import ImageContent, TextContent
        text = self._oracle_state_text()
        events = list(out.events)
        cur = None
        for i in range(len(events) - 1, -1, -1):
            content, _ = self._content_of(events[i])
            if content and any(isinstance(c, ImageContent) for c in content):
                cur = i
                break
        if not text or cur is None:
            with self._tlock:
                self._state_current = None
            return out
        seg = self._state_seg(text)
        content, kind = self._content_of(events[cur])
        at = next(j for j, c in enumerate(content) if isinstance(c, ImageContent))
        content = content[:at] + [TextContent(text=seg.text)] + content[at:]
        events[cur] = self._with_content(events[cur], kind, content)
        with self._tlock:
            self._state_current = seg.id
            self.n_state_steps += 1
            self.state_chars_last = len(text)
        return out.model_copy(update={"events": events})

    def expected_contents(self) -> set[str] | None:
        ids = super().expected_contents()
        if ids is not None and self._prog_segs:
            with self._tlock:
                ids = (ids - {s.id for s in self._prog_segs.values()}) | ({self._prog_current} if self._prog_current else set())
        if ids is not None and self._alog_segs:
            with self._tlock:
                ids = (ids - {s.id for s in self._alog_segs.values()}) | ({self._alog_current} if self._alog_current else set())
        if ids is None or not self._state_segs:
            return ids
        with self._tlock:
            all_state = {s.id for s in self._state_segs.values()}
            cur = self._state_current
        return (ids - all_state) | ({cur} if cur else set())

    def store_state(self):
        out = super().store_state() or {}
        if self.xml:
            out.pop("n_summary_calls", None)
            out.pop("n_summary_failures", None)
            covs = [d["coverage"] for d in self._cov.values() if d.get("has_xml")]
            out["text_source"] = self.text_source
            out.update({"n_xml_text": self.n_xml_text, "xml_text_chars": self.xml_text_chars,
                        "n_xml_missing": len(self._xml_missing), "n_forced_text": len(self._forced),
                        "coverage_mean": (sum(covs) / len(covs)) if covs else None})
        if self.full_text:
            out["n_full_text"] = self.n_full_text
        if self.text_in_budget:
            out.update({"n_as_text": len(self._as_text), "n_text_dropped": self.n_text_dropped,
                        "n_downgraded": self.n_downgraded,
                        "text_tokens_held": sum(self._ttok_cache.get(p, 0) for p in self._as_text),
                        "placeholder_tokens_held": len(self._dropped) * self._placeholder_tokens()})
        if self.protect_recent or self.thin_text or self.min_text_chars or self.progress_note:
            out.update({"n_protected": self.n_protected, "n_thin_deferred": self.n_thin_deferred,
                        "n_short": len(self._shorts), "n_progress_steps": self.n_progress_steps})
        if self.final_restore or self.action_log:
            out.update({"n_final_restored": self.n_final_restored, "n_action_log_steps": self.n_action_log_steps})
        if self.keep_cropped:
            out["n_kept_cropped"] = self.n_kept_cropped
        if self.oracle_state:
            out.update({"n_state_steps": self.n_state_steps, "state_chars_last": self.state_chars_last})
        return out or None
