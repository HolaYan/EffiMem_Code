"""LongDocURL-FT: the zero-shot transfer set (docs/compact-visual-memory-method.md §6; paper Tab. tr-ldu).

Questions (public LongDocURL jsonl) kept when ALL hold:
  * evidence_sources contains "Figure" or "Table";
  * answer_format in {String, Integer, Float, List};
  * answerable: the answer is not empty, "not answerable" or "none" (case-insensitive).
Window: the question's official contiguous page window (start_end_idx), 30 pages; each (doc_no, start) is one deck.
Every evidence page must fall in the first 28 pages of the window (the retired pages); page numbers are relative to
the window. Windows with any page whose merged grid has a side < 16 are dropped. Pages are rendered with pymupdf at
zoom = min(4, sqrt(1003520 / area_pt2)) and stored as JPEG (quality 90). OCR: as SlideVQA (RapidOCR, same distill).
Reported scale of the original run: 397 windows, 1,167 questions, 264 documents (check after building).

Output: one parquet with SlideVQA-like columns (deck_name, qa_id, question, answer_json, answer_format, evidence_pages,
doc_no, page_1..page_30); page bytes are stored only in the first row of each window (later rows: null pages), which
is all vagent.k16r.data.scan_parquet reads.
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path

from vagent.k16r import data as D

WINDOW_PAGES = 30
FORMATS_KEPT = ("String", "Integer", "Float", "List")


def answerable(a) -> bool:
    if a is None:
        return False
    if isinstance(a, list):
        return len(a) > 0
    s = str(a).strip().lower()
    return s not in ("", "not answerable", "none")


def keep_question(r: dict) -> bool:
    src = r.get("evidence_sources") or []
    src = [src] if isinstance(src, str) else list(src)
    return (any(s in ("Figure", "Table") for s in src) and str(r.get("answer_format")) in FORMATS_KEPT
            and answerable(r.get("answer")))


def window_of(r: dict, base: int = 1) -> tuple[int, int]:
    """(first page, last page), 1-based inclusive, from the official start_end_idx (`base`: index base of that
    field in the release; verified in E0 against the reported counts)."""
    s, e = (int(x) for x in r["start_end_idx"])
    return s - base + 1, e - base + 1


def relative_evidence(r: dict, start: int) -> list[int]:
    return [int(p) - start + 1 for p in (r.get("evidence_pages") or [])]


def render_page(doc, page_no: int, max_pixels: int = D.MAX_PIXELS) -> bytes:
    """1-based page -> JPEG bytes (quality 90) at zoom = min(4, sqrt(max_pixels / area))."""
    import fitz
    from PIL import Image
    page = doc[page_no - 1]
    area = float(page.rect.width * page.rect.height)
    zoom = min(4.0, math.sqrt(max_pixels / area))
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def select(rows: list[dict], base: int = 1, n_pages: int = WINDOW_PAGES) -> tuple[dict, dict]:
    """{(doc_no, start): [question rows with relative evidence]} and drop counts by reason (before rendering)."""
    out: dict = {}
    drops = {"filter": 0, "window_len": 0, "evidence_outside": 0}
    for r in rows:
        if not keep_question(r):
            drops["filter"] += 1
            continue
        s, e = window_of(r, base)
        if e - s + 1 != n_pages:
            drops["window_len"] += 1
            continue
        ev = relative_evidence(r, s)
        if not ev or min(ev) < 1 or max(ev) > n_pages - D.WINDOW:
            drops["evidence_outside"] += 1
            continue
        out.setdefault((str(r["doc_no"]), s), []).append({**r, "_rel_evidence": ev})
    return out, drops


def build(jsonl: str | Path, pdf_dir: str | Path, out_parquet: str | Path, base: int = 1, limit: int | None = None,
          log=print) -> dict:
    import fitz
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = [json.loads(l) for l in open(jsonl)]
    windows, drops = select(rows, base)
    keys = sorted(windows, key=lambda k: (k[0], k[1]))[:limit] if limit else sorted(windows)
    log(f"{len(rows)} questions; kept {sum(len(v) for v in windows.values())} in {len(windows)} windows; drops {drops}")
    cols = {c: [] for c in ["deck_name", "qa_id", "question", "answer_json", "answer_format", "evidence_pages",
                            "doc_no"] + [f"page_{i}" for i in range(1, WINDOW_PAGES + 1)]}
    n_grid_drop, kept_q, docs = 0, 0, set()
    for k, (doc_no, start) in enumerate(keys):
        with fitz.open(str(Path(pdf_dir) / f"{doc_no}.pdf")) as doc:
            if start + WINDOW_PAGES - 1 > doc.page_count:
                n_grid_drop += 1
                continue
            pages = [render_page(doc, p) for p in range(start, start + WINDOW_PAGES)]
        if not D.deck_pages_ok(pages):
            n_grid_drop += 1
            continue
        name = f"{doc_no}@{start}"
        docs.add(doc_no)
        for i, r in enumerate(windows[(doc_no, start)]):
            cols["deck_name"].append(name)
            cols["qa_id"].append(str(r["question_id"]))
            cols["question"].append(r["question"])
            cols["answer_json"].append(json.dumps(r["answer"], ensure_ascii=False))
            cols["answer_format"].append(str(r["answer_format"]))
            cols["evidence_pages"].append(r["_rel_evidence"])
            cols["doc_no"].append(doc_no)
            for p in range(WINDOW_PAGES):
                cols[f"page_{p + 1}"].append(pages[p] if i == 0 else None)
            kept_q += 1
        if (k + 1) % 20 == 0:
            log(f"{k + 1}/{len(keys)} windows rendered")
    schema = pa.schema([("deck_name", pa.string()), ("qa_id", pa.string()), ("question", pa.string()),
                        ("answer_json", pa.string()), ("answer_format", pa.string()),
                        ("evidence_pages", pa.list_(pa.int64())), ("doc_no", pa.string())]
                       + [(f"page_{i}", pa.binary()) for i in range(1, WINDOW_PAGES + 1)])
    Path(out_parquet).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols, schema=schema), str(out_parquet), row_group_size=64)
    stats = {"windows": len(set(cols["deck_name"])), "questions": kept_q, "documents": len(docs),
             "dropped_windows_grid_or_length": n_grid_drop, "drops_before_render": drops,
             "expected": {"windows": 397, "questions": 1167, "documents": 264}}
    log(json.dumps(stats))
    return stats


def ldu_row(r: dict) -> dict:
    """scan_parquet row_fn for the LongDocURL-FT parquet."""
    a = json.loads(r["answer_json"])
    return {"deck": r["deck_name"], "qa_id": r["qa_id"], "question": r["question"],
            "answer": ", ".join(str(x) for x in a) if isinstance(a, list) else str(a),   # teacher-forced target
            "evidence": r["evidence_pages"] or [], "answer_format": r["answer_format"], "cluster": str(r["doc_no"]),
            "extra": {"answer_raw": a, "doc_no": str(r["doc_no"])}}
