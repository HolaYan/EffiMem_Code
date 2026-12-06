"""Decks, qualification, splits, OCR texts and the shared prompt (docs/compact-visual-memory-method.md §1, §3, §6).

A deck = the ordered pages of one slide deck (SlideVQA) or one 30-page LongDocURL window (LongDocURL-FT), with its
questions. The last WINDOW = 2 pages are window pages (always native); pages 0 .. n-3 are retired pages. The split
does not depend on the question. Every condition encodes every page and uses EXACTLY the same text; only the
visual tokens of the retired pages differ (vagent/k16r/conditions.py).

Storage: page bytes stay inside parquet shards (the scratch inode quota is tight; see vagent/pvm/data_slidevqa.py).
`scan_parquet` builds a deck index once (deck -> shard / row group / row of its first row, page sizes, questions);
`DeckStore` loads one deck's pages on demand. The index holds dataset text (questions, answers), so it lives under
data/ (not in git); configs/splits/ only gets deck names and qa ids.
"""
from __future__ import annotations

import io
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

SYSTEM = "You read a slide deck one page at a time and then answer a question about it. Answer with a short phrase."
MAX_PIXELS, MIN_PIXELS, FACTOR = 1003520, 16384, 32      # smart_resize(factor 32) limits of the reader
WINDOW = 2                                               # last two pages: native in every condition
OCR_MAX_CHARS, OCR_MIN_SCORE = 4000, 0.5
MIN_GRID_SIDE = 16                                       # every page's merged grid must have short side >= 16
DEV_SEED, DEV_DECKS = 51, 60                             # random.Random(51).sample(sorted(decks), 60)


@dataclass
class Question:
    qa_id: str
    question: str
    answer: str
    evidence: list                      # 1-based page numbers within the deck / window
    answer_format: str | None = None    # LongDocURL-FT only (String / Integer / Float / List)
    extra: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"qa_id": self.qa_id, "question": self.question, "answer": self.answer, "evidence": self.evidence,
                "answer_format": self.answer_format, "extra": self.extra}

    @classmethod
    def from_json(cls, d: dict) -> "Question":
        return cls(str(d["qa_id"]), d["question"], d["answer"], [int(x) for x in d["evidence"]],
                   d.get("answer_format"), d.get("extra") or {})


@dataclass
class Deck:
    name: str
    pages: list = field(repr=False)     # image bytes per page, in order
    questions: list
    cluster: str = ""                   # bootstrap cluster (SlideVQA: the deck; LongDocURL: doc_no)

    @property
    def n(self) -> int:
        return len(self.pages)

    @property
    def retired(self) -> list[int]:
        return list(range(self.n - WINDOW))

    @property
    def window(self) -> list[int]:
        return list(range(self.n - WINDOW, self.n))


# ---- qualification ------------------------------------------------------------------------------------
def merged_grid(w: int, h: int) -> tuple[int, int]:
    """(h2, w2): the merged token grid of a w x h image under the reader's smart_resize."""
    from vagent.core.vision import smart_resize
    rh, rw = smart_resize(h, w, FACTOR, MIN_PIXELS, MAX_PIXELS)
    return rh // FACTOR, rw // FACTOR


def image_size(b: bytes) -> tuple[int, int]:
    from PIL import Image
    with Image.open(io.BytesIO(b)) as im:
        return im.size


def deck_pages_ok(pages: list) -> bool:
    """Deck level, page part: n > 2, every page present, every page's merged grid has short side >= 16."""
    if len(pages) <= WINDOW or any(p is None for p in pages):
        return False
    return all(min(merged_grid(*image_size(p))) >= MIN_GRID_SIDE for p in pages)


def sizes_ok(sizes: list) -> bool:
    return len(sizes) > WINDOW and all(s is not None and min(merged_grid(*s)) >= MIN_GRID_SIDE for s in sizes)


def question_ok(q: Question, n: int) -> bool:
    """Question level: evidence non-empty and every evidence page (1-based) before the last two pages."""
    return bool(q.evidence) and min(q.evidence) >= 1 and max(q.evidence) <= n - WINDOW


# ---- parquet index ------------------------------------------------------------------------------------
def _bytes(v):
    if v is None:
        return None
    if isinstance(v, dict):
        return v.get("bytes")
    return bytes(v)


def _page_cols(names) -> list[str]:
    cols = [c for c in names if c.startswith("page_")]
    return sorted(cols, key=lambda c: int(c.split("_")[1]))


def scan_parquet(shards, root: str | Path | None = None, row_fn=None) -> dict:
    """{deck: {"loc": [shard (relative to root), row group, row], "sizes": [[w, h] | None ...], "cluster",
    "questions": [Question json]}} over the shards, in shard order. `row_fn(row) -> dict` maps a parquet row to
    {deck, qa_id, question, answer, evidence[, answer_format, cluster, extra]} (default: SlideVQA columns)."""
    import pyarrow.parquet as pq
    row_fn = row_fn or slidevqa_row
    out: dict = {}
    for path in shards:
        path = Path(path)
        f = pq.ParquetFile(str(path))
        pcols = _page_cols(f.schema_arrow.names)
        meta_cols = [c for c in f.schema_arrow.names if not c.startswith("page_")]
        rel = str(path.relative_to(root)) if root else str(path)
        for rg in range(f.num_row_groups):
            meta = f.read_row_group(rg, columns=meta_cols).to_pylist()
            todo = [i for i, r in enumerate(meta) if row_fn(r)["deck"] not in out]
            pages_tbl = f.read_row_group(rg, columns=pcols).to_pylist() if todo else None
            for i, r in enumerate(meta):
                q = row_fn(r)
                d = out.get(q["deck"])
                if d is None:
                    pages = [_bytes(pages_tbl[i][c]) for c in pcols]
                    while pages and pages[-1] is None:      # shorter decks: trailing empty columns
                        pages.pop()
                    d = out[q["deck"]] = {"loc": [rel, rg, i], "cluster": q.get("cluster", q["deck"]),
                                          "sizes": [list(image_size(p)) if p is not None else None for p in pages],
                                          "questions": []}
                d["questions"].append(Question(str(q["qa_id"]), q["question"], str(q["answer"]),
                                               [int(x) for x in q["evidence"] or []], q.get("answer_format"),
                                               q.get("extra") or {}).to_json())
    return out


def slidevqa_row(r: dict) -> dict:
    return {"deck": r["deck_name"], "qa_id": r["qa_id"], "question": r["question"], "answer": r["answer"],
            "evidence": r.get("evidence_pages") or []}


def qualify(index: dict) -> dict:
    """Decks with all pages present and grids >= 16, keeping only their qualifying questions; decks left with no
    question are dropped. Selection never looks at answers."""
    out = {}
    for name, d in index.items():
        if not sizes_ok(d["sizes"]):
            continue
        n = len(d["sizes"])
        qs = [q for q in d["questions"] if question_ok(Question.from_json(q), n)]
        if qs:
            out[name] = {**d, "questions": qs}
    return out


def dev_split(decks, seed: int = DEV_SEED, n_dev: int = DEV_DECKS) -> tuple[list, list]:
    """(dev, train) deck names: random.Random(51).sample(sorted(decks), 60) is dev, the rest train (sorted)."""
    s = sorted(decks)
    dev = random.Random(seed).sample(s, n_dev)
    dev_set = set(dev)
    return dev, [d for d in s if d not in dev_set]


class DeckStore:
    """Loads decks from a scan_parquet index (json path or dict). Keeps the last row group of each shard."""

    def __init__(self, index: dict | str | Path, root: str | Path | None = None):
        if not isinstance(index, dict):
            index = json.load(open(index))
        self.index = index.get("decks", index)
        self.root = Path(root) if root else None
        self._files: dict = {}
        self._rg_cache: dict = {}

    def names(self) -> list[str]:
        return list(self.index)

    def questions(self, name: str) -> list[Question]:
        return [Question.from_json(q) for q in self.index[name]["questions"]]

    def _pages(self, loc) -> list:
        import pyarrow.parquet as pq
        shard, rg, row = loc
        path = self.root / shard if self.root else Path(shard)
        f = self._files.get(path)
        if f is None:
            f = self._files[path] = pq.ParquetFile(str(path))
        key = (str(path), rg)
        tbl = self._rg_cache.get(str(path))
        if tbl is None or tbl[0] != key:
            tbl = (key, f.read_row_group(rg, columns=_page_cols(f.schema_arrow.names)))
            self._rg_cache[str(path)] = tbl
        r = tbl[1].slice(row, 1).to_pylist()[0]
        pages = [_bytes(r[c]) for c in _page_cols(r.keys())]
        while pages and pages[-1] is None:
            pages.pop()
        return pages

    def get(self, name: str) -> Deck:
        d = self.index[name]
        pages = self._pages(d["loc"])
        assert len(pages) == len(d["sizes"]), (name, len(pages), len(d["sizes"]))
        return Deck(name, pages, self.questions(name), d.get("cluster") or name)


# ---- OCR texts ----------------------------------------------------------------------------------------
def load_ocr(path: str | Path) -> dict:
    """{deck: {page (1-based str): [[text, box, score], ...]}} from experiments/svqa_ocr.py-style caches
    (one or several files, comma separated)."""
    out: dict = {}
    for p in str(path).split(","):
        d = json.load(open(p))
        for deck, pages in d.get("pages", d).items():
            out.setdefault(deck, {}).update(pages)
    return out


def page_texts(ocr: dict, deck: str, n: int) -> dict:
    """{0-based retired page: distilled OCR text} (RapidOCR lines with score >= 0.5, reading order, exact duplicates
    dropped, joined by newlines, capped at 4000 chars with "…"); window pages never carry text."""
    from vagent.memory.ocr_text import OcrLine, ocr_distill
    pages = (ocr or {}).get(deck) or {}
    out = {}
    for j in range(n - WINDOW):
        lines = pages.get(str(j + 1))
        if lines is None:
            raise KeyError(f"OCR cache has no page {j + 1} of {deck} (run the OCR step for this split)")
        t = ocr_distill([OcrLine.from_list(x) for x in lines], max_chars=OCR_MAX_CHARS, min_score=OCR_MIN_SCORE).text
        if t:
            out[j] = t
    return out


def text_hash(texts: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(sorted(texts.items()), ensure_ascii=False).encode()).hexdigest()


# ---- prompt -------------------------------------------------------------------------------------------
def messages(question: str, n: int, texts: dict) -> list:
    """The prompt shared by every condition (one image placeholder per page, in page order):
    system; "Question: {q}"; per page one user turn - retired: "[page j+1, its text:\\n{ocr}]" (or "[page j+1]"
    without OCR text) then the page's visual tokens; window: "[page j+1]" then the native image; finally
    "Answer the question."."""
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": [{"type": "text", "text": f"Question: {question}"}]}]
    for j in range(n):
        t = texts.get(j) if j < n - WINDOW else None
        head = f"[page {j + 1}, its text:\n{t}]" if t else f"[page {j + 1}]"
        msgs.append({"role": "user", "content": [{"type": "text", "text": head}, {"type": "image"}]})
    msgs.append({"role": "user", "content": [{"type": "text", "text": "Answer the question."}]})
    return msgs
