"""DocEnv: agentic document reading (docs/agent-runtime-architecture.md §5.2). Shared by MMLongBench-Doc, SlideVQA, XL-DocBench."""
from __future__ import annotations

import hashlib
import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from vagent.core.types import Kind, Observation, ToolSpec
from vagent.envs.base import Env

_TOKEN = re.compile(r"\w+")
LABEL_CACHE = Path(__file__).resolve().parents[2] / "data" / "_render_cache" / "labeled"
MIN_TEXT_CHARS = 20  # a page "has a text layer" if it yields more than this many non-space characters


def labeled_image(src: Path, label: str, cache_dir: Path = LABEL_CACHE, inplace: bool = False) -> Path:
    """Copy of `src` with a band on top stating `label` (the PHYSICAL page number). Harnesses may move
    images away from the text that names them (OpenHands puts tool images in a separate message), and
    models then read the page number PRINTED in the page, which is often off by one or more (analysis
    0929-01 MMLB B5/H1). Printing the physical number into the image keeps the two together anywhere."""
    from PIL import ImageDraw, ImageFont

    if inplace:  # a per-episode file used once (crops): keep it where it is, in the run's media dir
        out = Path(src)
    else:
        key = hashlib.sha1(f"{Path(src).resolve()}|{label}".encode()).hexdigest()[:20]
        out = Path(cache_dir) / f"{key}.png"
        if out.exists():
            return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        band = max(28, im.width // 28)
        canvas = Image.new("RGB", (im.width, im.height + band), (255, 255, 255))
        canvas.paste(im, (0, band))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.load_default(size=int(band * 0.7))
        except TypeError:  # Pillow < 10.1
            font = ImageFont.load_default()
        draw.rectangle([0, 0, im.width, band - 1], fill=(235, 235, 235))
        draw.text((10, band * 0.12), label, fill=(0, 0, 0), font=font)
        tmp = out.with_suffix(f".{threading.get_ident()}.tmp.png")
        canvas.save(tmp)
        tmp.replace(out)
    return out


def has_text_layer(doc: "DocHandle") -> bool:
    """False for scanned / image-only PDFs: search_text would return nothing on them (MMLB B6)."""
    try:
        return any(len(t.strip()) > MIN_TEXT_CHARS for t in doc.page_texts())
    except Exception:
        return False


@dataclass
class DocHandle:
    """A document = ordered page images (+ optional page texts). Pages are 1-indexed in tools."""

    doc_id: str
    n_pages: int
    page_image_fn: object  # callable(i:int 0-based) -> Path
    page_text_fn: object | None = None  # callable() -> list[str]
    crop_fn: object | None = None  # callable(i, bbox01, out_path) -> Path  (hi-res crop)
    meta: dict = field(default_factory=dict)

    def page_image(self, i: int) -> Path:
        return self.page_image_fn(i)

    def page_texts(self) -> list[str]:
        return self.page_text_fn() if self.page_text_fn else []


class DocStore:
    """Renders PDFs to page PNGs lazily at a fixed DPI, cached on disk by content hash."""

    _locks: dict[str, threading.Lock] = {}
    _glock = threading.Lock()

    def __init__(self, cache_dir: str | Path, dpi: int = 144, crop_dpi: int = 288):
        self.cache_dir = Path(cache_dir)
        self.dpi, self.crop_dpi = dpi, crop_dpi

    def _lock(self, key: str) -> threading.Lock:
        with self._glock:
            return self._locks.setdefault(key, threading.Lock())

    def open_pdf(self, pdf_path: str | Path, doc_id: str | None = None) -> DocHandle:
        import pymupdf as fitz

        pdf_path = Path(pdf_path)
        st = pdf_path.stat()
        key = hashlib.sha1(f"{pdf_path.resolve()}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:16]
        ddir = self.cache_dir / f"{pdf_path.stem[:40]}_{key}"
        ddir.mkdir(parents=True, exist_ok=True)
        meta_p = ddir / "meta.json"
        if meta_p.exists():
            n = json.load(open(meta_p))["n_pages"]
        else:
            with fitz.open(pdf_path) as d:
                n = d.page_count
            json.dump({"n_pages": n, "src": str(pdf_path), "dpi": self.dpi}, open(meta_p, "w"))

        def page_image(i: int) -> Path:
            out = ddir / f"p{i + 1:04d}_{self.dpi}dpi.png"
            if not out.exists():
                with self._lock(str(out)):
                    if not out.exists():
                        with fitz.open(pdf_path) as d:
                            pix = d[i].get_pixmap(dpi=self.dpi)
                            tmp = out.with_suffix(".tmp.png")
                            pix.save(tmp)
                            tmp.replace(out)
            return out

        def page_texts() -> list[str]:
            tp = ddir / "text.json"
            if not tp.exists():
                with self._lock(str(tp)):
                    if not tp.exists():
                        with fitz.open(pdf_path) as d:
                            texts = [p.get_text("text") for p in d]
                        json.dump(texts, open(tp, "w"))
            return json.load(open(tp))

        def crop(i: int, bbox01: tuple[float, float, float, float], out_path: Path) -> Path:
            with fitz.open(pdf_path) as d:
                page = d[i]
                r = page.rect
                x0, y0, x1, y1 = bbox01
                clip = fitz.Rect(r.x0 + x0 * r.width, r.y0 + y0 * r.height, r.x0 + x1 * r.width, r.y0 + y1 * r.height)
                page.get_pixmap(dpi=self.crop_dpi, clip=clip).save(out_path)
            return out_path

        return DocHandle(doc_id=doc_id or pdf_path.name, n_pages=n, page_image_fn=page_image,
                         page_text_fn=page_texts, crop_fn=crop, meta={"src": str(pdf_path), "dpi": self.dpi})

    @staticmethod
    def from_images(doc_id: str, image_paths: list[str | Path], texts: list[str] | None = None) -> DocHandle:
        paths = [Path(p) for p in image_paths]

        def crop(i, bbox01, out_path):
            with Image.open(paths[i]) as im:
                w, h = im.size
                x0, y0, x1, y1 = bbox01
                c = im.crop((int(x0 * w), int(y0 * h), max(int(x1 * w), int(x0 * w) + 1), max(int(y1 * h), int(y0 * h) + 1)))
                c = c.resize((c.width * 2, c.height * 2))  # upsample, like a hi-dpi re-render
                c.convert("RGB").save(out_path)
            return out_path

        return DocHandle(doc_id=doc_id, n_pages=len(paths), page_image_fn=lambda i: paths[i],
                         page_text_fn=(lambda: texts) if texts else None, crop_fn=crop)


CROP_REPEAT = ("You already cropped exactly this region at step {step}; it is unchanged, so no new image is returned. "
               "Use what you saw then, crop a different region, or call `finish`.")
CROP_MANY = ("Note: this is crop number {n} of page {p}. If you already have the information you need, call "
             "`finish` with your answer.")

FINAL_ANSWER_PROMPT = ("You have reached the step limit. Call `finish` now with your best answer based on what you "
                       "have seen so far.")


class DocEnv(Env):
    final_answer_prompt = FINAL_ANSWER_PROMPT   # backends send it once at max_steps (one extra call)
    final_answer_tool = "finish"                # ... and that call may only call this tool (named tool_choice)
    forced_tool = None
    injected_texts = (FINAL_ANSWER_PROMPT,)
    def __init__(self, episode_id, registry, media_dir, docs: list[DocHandle], question: str,
                 pages_per_view: int = 4, search_top_k: int = 5, enable_crop: bool = True,
                 enable_search: bool | None = None, answer_hint: str = "", allow_unanswerable: bool = True,
                 label_pages: bool = True, crop_guard: int = 0):
        super().__init__(episode_id, registry, media_dir)
        self.docs = {d.doc_id: d for d in docs}
        self.doc_order = [d.doc_id for d in docs]
        self.question = question
        self.pages_per_view = pages_per_view
        self.search_top_k = search_top_k
        self.enable_crop = enable_crop
        # search needs a real text layer, not just a text extractor (scanned PDFs yield empty pages)
        self.no_text_docs = [d.doc_id for d in docs if not (d.page_text_fn and has_text_layer(d))]
        has_text = len(self.no_text_docs) < len(docs)
        self.enable_search = has_text if enable_search is None else (enable_search and has_text)
        self.allow_unanswerable = allow_unanswerable
        self.label_pages = label_pages
        # 2026-10-23 (D1): crop loops (same page cropped 8-28 times until max_steps) caused most method-vs-full losses.
        # crop_guard=N > 0: an exact repeat of an earlier crop returns no new image, and from the N-th crop of a page
        # on the result carries a reminder to finish. 0 = off (runs before 10-23).
        self.crop_guard = crop_guard
        self._crops: dict[tuple, int] = {}
        self._crops_per_page: dict[tuple, int] = {}
        self.info["no_text_layer_docs"] = list(self.no_text_docs)
        self.answer_hint = answer_hint
        self._bm25 = None
        self.info["viewed_pages"] = []

    # ------------------------------------------------------------------------------------------
    def _reset(self) -> Observation:
        lines = [f"Question: {self.question}", "", "Documents:"]
        for did in self.doc_order:
            lines.append(f"- doc_id={did!r}: {self.docs[did].n_pages} pages")
        if self.answer_hint:
            lines += ["", self.answer_hint]
        return Observation(segments=[self.text_seg("\n".join(lines), kind=Kind.TASK)])

    def _doc_label(self, d) -> str:
        return f"[{d.doc_id}] " if len(self.doc_order) > 1 else ""

    def _page_png(self, d, p: int) -> Path:
        src = d.page_image(p - 1)
        return labeled_image(src, f"{self._doc_label(d)}page {p} of {d.n_pages}") if self.label_pages else src

    def _doc(self, doc_id: str | None):
        if doc_id is None:
            if len(self.doc_order) == 1:
                return self.docs[self.doc_order[0]], None
            return None, f"doc_id is required; choose one of {self.doc_order}"
        d = self.docs.get(doc_id)
        if d is None:   # 2026-10-29: readers served in text tool mode drop the extension / add quotes; resolve by stem
            key = str(doc_id).strip().strip("'\"").lower()
            hits = [k for k in self.doc_order if k.lower() == key or k.rsplit(".", 1)[0].lower() == key.rsplit(".", 1)[0]]
            if len(hits) == 1:
                d = self.docs[hits[0]]
        return (d, None) if d else (None, f"unknown doc_id {doc_id!r}; choose one of {self.doc_order}")

    def tools(self) -> list[ToolSpec]:
        doc_prop = {"doc_id": {"type": "string", "description": "Document id (optional when there is one document)."}}
        tools = [
            ToolSpec("get_doc_info", "List the documents with their page counts (and outline if available).",
                     {"type": "object", "properties": {}, "additionalProperties": False}, self._t_info),
            ToolSpec("view_pages", f"View up to {self.pages_per_view} pages as images. Page numbers are PHYSICAL "
                     "positions in the file (1 = first page), which can differ from page numbers printed on the "
                     "pages; each image is labelled with its physical page number at the top.",
                     {"type": "object", "properties": {"pages": {"type": "array", "items": {"type": "integer"},
                                                                  "minItems": 1}, **doc_prop},
                      "required": ["pages"], "additionalProperties": False}, self._t_view),
        ]
        if self.enable_search:
            tools.append(ToolSpec(
                "search_text", "Keyword search over the text layer of the document(s); returns matching pages with snippets.",
                {"type": "object", "properties": {"query": {"type": "string"}, "top_k": {"type": "integer", "minimum": 1, "maximum": 20},
                                                  **doc_prop}, "required": ["query"], "additionalProperties": False},
                self._t_search))
        if self.enable_crop:
            tools.append(ToolSpec(
                "crop_region", "Zoom into a region of a page (physical page number, as labelled on the page images). "
                "bbox=[x0,y0,x1,y1] in 0-1000 relative page coordinates.",
                {"type": "object", "properties": {"page": {"type": "integer"}, "bbox": {"type": "array", "items": {"type": "number"},
                                                                                        "minItems": 4, "maxItems": 4}, **doc_prop},
                 "required": ["page", "bbox"], "additionalProperties": False}, self._t_crop))
        desc = "Submit the final answer and end the task. For several items pass a list of strings."
        if self.allow_unanswerable:
            desc += " If the documents do not contain the answer, answer 'Not answerable'."
        tools.append(ToolSpec(
            "finish", desc,
            # a list answer used to be declared as a string and got concatenated ("ab"); MMLB B1
            {"type": "object", "properties": {"answer": {"anyOf": [{"type": "string"},
                                                                   {"type": "array", "items": {"type": "string"}}]}},
             "required": ["answer"], "additionalProperties": False},
            self._t_finish, terminal=True))
        return tools

    # ---- tools -------------------------------------------------------------------------------
    def _t_info(self, args) -> Observation:
        lines = [f"doc_id={did!r}: {self.docs[did].n_pages} pages" for did in self.doc_order]
        return Observation(segments=[self.text_seg("\n".join(lines), tool_result=True)])

    def _t_view(self, args) -> Observation:
        d, err = self._doc(args.get("doc_id"))
        if err:
            return self.error_obs(err)
        pages = list(dict.fromkeys(args["pages"]))
        if len(pages) > self.pages_per_view:
            return self.error_obs(f"At most {self.pages_per_view} pages per call; got {len(pages)}.")
        bad = [p for p in pages if not 1 <= p <= d.n_pages]
        if bad:
            return self.error_obs(f"Pages out of range {bad}; document has {d.n_pages} pages.")
        segs = []
        for p in pages:
            segs.append(self.text_seg(f"[{d.doc_id} page {p}]", tool_result=True))
            segs.append(self.image_seg(self._page_png(d, p), page=p, doc_id=d.doc_id))
            self.info["viewed_pages"].append([d.doc_id, p])
        return Observation(segments=segs)

    def _t_search(self, args) -> Observation:
        from rank_bm25 import BM25Okapi

        if self._bm25 is None:
            corpus, index = [], []
            for did in self.doc_order:
                for i, t in enumerate(self.docs[did].page_texts()):
                    corpus.append([w.lower() for w in _TOKEN.findall(t)] or [""])
                    index.append((did, i, t))
            self._bm25 = (BM25Okapi(corpus), index)
        bm25, index = self._bm25
        doc_filter = args.get("doc_id")
        q = [w.lower() for w in _TOKEN.findall(args["query"])]
        scores = bm25.get_scores(q) if q else []
        order = sorted(range(len(index)), key=lambda i: -scores[i]) if len(scores) else []
        k = args.get("top_k") or self.search_top_k
        lines = []
        for i in order:
            did, pi, text = index[i]
            if doc_filter and did != doc_filter:
                continue
            if scores[i] <= 0 or len(lines) >= k:
                break
            lines.append(f"{did} page {pi + 1} (score {scores[i]:.2f}): {_snippet(text, q)}")
        out = "\n".join(lines) if lines else "No matching pages."
        if self.no_text_docs:
            out += ("\nNote: these documents have no text layer, so search cannot see them; use view_pages: "
                    + ", ".join(self.no_text_docs))
        return Observation(segments=[self.text_seg(out, tool_result=True)])

    def _t_crop(self, args) -> Observation:
        d, err = self._doc(args.get("doc_id"))
        if err:
            return self.error_obs(err)
        p = args["page"]
        if not 1 <= p <= d.n_pages:
            return self.error_obs(f"Page out of range; document has {d.n_pages} pages.")
        x0, y0, x1, y1 = [min(max(v / 1000.0, 0.0), 1.0) for v in args["bbox"]]
        if x1 <= x0 or y1 <= y0:
            return self.error_obs("Invalid bbox: need x0<x1 and y0<y1 (0-1000 scale).")
        if self.label_pages:
            # 2026-10-21: the model's 0-1000 coordinates refer to the page image it saw, which has the page-number
            # band on top (labeled_image); map them onto the page itself (they were applied unshifted before:
            # crops ~2-3% of the height too high on portrait pages, ~6% on slides)
            with Image.open(d.page_image(p - 1)) as im:
                w, h = im.size
            band = max(28, w // 28)
            y0, y1 = [min(max((v * (h + band) - band) / h, 0.0), 1.0) for v in (y0, y1)]
            if y1 <= y0:
                return self.error_obs("Invalid bbox: the box is inside the page-number band, not on the page.")
        if self.crop_guard:
            key = (d.doc_id, p, tuple(round(float(v), 1) for v in args["bbox"]))
            if key in self._crops:
                self.info["n_crop_repeats"] = self.info.get("n_crop_repeats", 0) + 1
                return Observation(segments=[self.text_seg(CROP_REPEAT.format(step=self._crops[key]), tool_result=True)])
            self._crops[key] = self.step_idx
            n = self._crops_per_page[(d.doc_id, p)] = self._crops_per_page.get((d.doc_id, p), 0) + 1
        out = self.media_dir / f"s{self.step_idx:03d}_crop_{d.doc_id[:20]}_p{p}_{self._n_seg}.png"
        d.crop_fn(p - 1, (x0, y0, x1, y1), out)
        # normalize numbers: harnesses may coerce ints to floats (OpenHands does), which must not change the prompt
        bbox = [int(v) if float(v).is_integer() else round(float(v), 1) for v in args["bbox"]]
        if self.label_pages:
            out = labeled_image(out, f"{self._doc_label(d)}page {p} of {d.n_pages} (crop)", inplace=True)
        segs = [self.text_seg(f"[{d.doc_id} page {p} crop {bbox}]", tool_result=True),
                self.image_seg(out, page=p, doc_id=d.doc_id, crop=args["bbox"])]
        if self.crop_guard and n >= self.crop_guard:
            segs.append(self.text_seg(CROP_MANY.format(n=n, p=p), tool_result=True))
        return Observation(segments=segs)

    def _t_finish(self, args) -> Observation:
        ans = args["answer"]
        if isinstance(ans, (list, tuple)) and len(ans) == 1:   # ["SGD"] is the answer SGD
            ans = ans[0]
        if isinstance(ans, (list, tuple)):  # one string the official scorers can parse back into a list
            ans = json.dumps([str(a) for a in ans], ensure_ascii=False)
        self.finish(ans)
        return Observation(segments=[self.text_seg("Answer submitted.", tool_result=True)])


def _snippet(text: str, q: list[str], width: int = 160) -> str:
    low = text.lower()
    pos = min((low.find(w) for w in q if low.find(w) >= 0), default=0)
    s = text[max(0, pos - width // 2): pos + width // 2]
    return " ".join(s.split())
