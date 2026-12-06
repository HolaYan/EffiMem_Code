"""Verbatim page text from the PDF text layer: the document counterpart of xml_text.py / ocr_text.py (2026-10-19).

A document page image that leaves the prompt is replaced, in place, by the text the PDF itself carries for that
page (pymupdf `get_text("text")`, the same text `search_text` indexes): no model call, nothing paraphrased. A crop
(`crop_region`) gets the text inside its box only. Same distillation as the OCR text: one source line per output
line, whitespace collapsed, empty lines dropped, capped at `max_chars` with the same "…" truncation. Lines are
NOT deduplicated (tables repeat values). A page without a text layer (scanned) yields no text -> the policy falls
back to the plain placeholder, as for a screen without XML.
"""
from __future__ import annotations

from vagent.memory.xml_text import Distilled


def _clean(s: str) -> str:
    return " ".join(str(s or "").split())


def text_distill(raw: str | None, max_chars: int = 1000) -> Distilled:
    lines = [t for t in (_clean(l) for l in str(raw or "").splitlines()) if t]
    if not lines:
        return Distilled(text="")
    out, used, truncated = [], 0, False
    for ln in lines:
        add = len(ln) + (1 if out else 0)
        if used + add > max_chars:
            room = max_chars - used - (1 if out else 0) - 1
            if room > 8:
                out.append(ln[:room] + "…")
            truncated = True
            break
        out.append(ln)
        used += add
    text = "\n".join(out)
    return Distilled(text=text, n_nodes=len(lines), n_chars=len(text), truncated=truncated, lines=lines)


def page_raw_text(doc, page: int, crop: list | tuple | None = None) -> str:
    """Text layer of physical page `page` (1-based) of a DocHandle; with `crop` ([x0, y0, x1, y1] on the 0-1000
    scale of the crop_region tool) only the text inside that box (needs the PDF: doc.meta["src"])."""
    if crop is not None and (doc.meta or {}).get("src"):
        import pymupdf as fitz
        x0, y0, x1, y1 = [min(max(float(v) / 1000.0, 0.0), 1.0) for v in crop]
        with fitz.open(doc.meta["src"]) as d:
            r = d[page - 1].rect
            clip = fitz.Rect(r.x0 + x0 * r.width, r.y0 + y0 * r.height, r.x0 + x1 * r.width, r.y0 + y1 * r.height)
            return d[page - 1].get_text("text", clip=clip)
    texts = doc.page_texts()
    return texts[page - 1] if 0 < page <= len(texts) else ""
