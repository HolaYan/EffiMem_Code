"""Verbatim screen text from the SCREENSHOT (OCR): the screenshot-only counterpart of xml_text.py.

The paper's main path may only use the screenshot (OCR); the
UI-hierarchy XML is an extra structured channel, kept as the labelled auxiliary setting. This module turns
OCR output into the same kind of text block xml_text.distill() produces, so `hist_text` prompts differ only in
the text itself:
  * lines grouped into visual rows (vertical centres within half the median line height), rows top to bottom,
    left to right within a row; exact duplicates dropped; recognitions below `min_score` dropped
  * the same length cap (`max_chars`, default 1000) and the same "…" truncation
  * no "app: <package>" header and no [input] / [checked] marks: the screenshot does not carry them (XML does)

OCR runs once per screenshot, offline (experiments/ocr_precompute.py), into one JSON file per task;
the policy only reads that cache (OcrStore), so the harness has no OCR dependency. Engines: PaddleOcrEngine
(PaddleOCR 3.x, PP-OCRv5: Chinese + English, the AndroTMem apps are Chinese).
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from vagent.memory.xml_text import Distilled


@dataclass
class OcrLine:
    text: str
    box: tuple[float, float, float, float]      # x0, y0, x1, y1 in screenshot pixels
    score: float = 1.0

    def to_list(self) -> list:
        return [self.text, [round(float(v), 1) for v in self.box], round(float(self.score), 4)]

    @classmethod
    def from_list(cls, x) -> "OcrLine":
        return cls(str(x[0]), tuple(float(v) for v in x[1]), float(x[2]))


def _clean(s: str) -> str:
    return " ".join(str(s or "").split())


def reading_order(lines: list[OcrLine]) -> list[OcrLine]:
    """Rows top to bottom (a line joins the current row if its vertical centre is within half the median line
    height of the row's first line), left to right inside a row."""
    if not lines:
        return []
    hs = sorted(max(1.0, l.box[3] - l.box[1]) for l in lines)
    tol = hs[len(hs) // 2] / 2
    by_y = sorted(lines, key=lambda l: ((l.box[1] + l.box[3]) / 2, l.box[0]))
    rows, cur, cy = [], [], None
    for l in by_y:
        c = (l.box[1] + l.box[3]) / 2
        if cur and abs(c - cy) > tol:
            rows.append(cur)
            cur = []
        if not cur:
            cy = c
        cur.append(l)
    rows.append(cur)
    return [l for r in rows for l in sorted(r, key=lambda l: l.box[0])]


def ocr_distill(lines: list[OcrLine], max_chars: int = 1000, min_score: float = 0.5) -> Distilled:
    """Verbatim OCR text of one screen, one recognized line per output line (cf. xml_text.distill)."""
    keep, seen = [], set()
    for l in reading_order([l for l in lines if l.score >= min_score and _clean(l.text)]):
        t = _clean(l.text)
        if t in seen:
            continue
        seen.add(t)
        keep.append(t)
    if not keep:
        return Distilled(text="")
    out, used, truncated = [], 0, False
    for ln in keep:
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
    return Distilled(text=text, n_nodes=len(keep), n_chars=len(text), truncated=truncated, lines=keep)


# ---- cache ---------------------------------------------------------------------------------------
def task_file(root: str | Path, task_id: str) -> Path:
    return Path(root) / (re.sub(r"[^A-Za-z0-9._-]", "_", str(task_id)) + ".json")


def save_task(root: str | Path, task_id: str, entries: dict, meta: dict) -> Path:
    """entries: {gold_pos: {"image_name", "size": [w, h], "lines": [OcrLine...], "t_s"}}."""
    p = task_file(root, task_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta, "entries": {str(k): {**v, "lines": [l.to_list() for l in v["lines"]]}
                                      for k, v in entries.items()}}
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(p)
    return p


class OcrStore:
    """Reads the per-task OCR cache. A missing task file is an error (never a silent fallback to XML)."""

    def __init__(self, dir: str, **_):
        self.dir = Path(dir)
        self._lock = threading.Lock()
        self._tasks: dict[str, dict] = {}
        self.meta: dict | None = None

    def _task(self, task_id: str) -> dict:
        with self._lock:
            if task_id not in self._tasks:
                p = task_file(self.dir, task_id)
                if not p.exists():
                    raise FileNotFoundError(f"OCR cache: {p} missing (run experiments/ocr_precompute.py)")
                d = json.loads(p.read_text())
                self._tasks[task_id] = d
                self.meta = d.get("meta")
            return self._tasks[task_id]

    def lines(self, task_id: str, gold_pos: int, image_path: str | None = None) -> list[OcrLine] | None:
        """OCR lines of one screenshot; None if the cache has no entry for it (image missing at OCR time)."""
        e = self._task(task_id)["entries"].get(str(gold_pos))
        if e is None:
            return None
        if image_path and e.get("image_name") and Path(image_path).name != e["image_name"]:
            raise ValueError(f"OCR cache: task {task_id} position {gold_pos} is {e['image_name']}, "
                             f"the episode shows {Path(image_path).name} (stale cache?)")
        return [OcrLine.from_list(x) for x in e["lines"]]


# ---- engines -------------------------------------------------------------------------------------
class PaddleOcrEngine:
    """PaddleOCR 3.x general OCR pipeline (default PP-OCRv5_server det + rec). Screenshots are upright, so the
    document orientation / unwarping / text-line orientation modules are off."""

    def __init__(self, det: str = "PP-OCRv5_server_det", rec: str = "PP-OCRv5_server_rec", device: str | None = None,
                 **kw):
        from paddleocr import PaddleOCR
        args = dict(text_detection_model_name=det, text_recognition_model_name=rec,
                    use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False, **kw)
        if device:
            args["device"] = device
        self.name = f"paddleocr:{det}+{rec}"
        self.args = {k: v for k, v in args.items()}
        self.ocr = PaddleOCR(**args)

    def __call__(self, image_path: str | Path) -> list[OcrLine]:
        res = self.ocr.predict(str(image_path))
        out: list[OcrLine] = []
        for r in res:
            out.extend(paddle_lines(r))
        return out


class RapidOcrEngine:
    """RapidOCR (PP-OCR detection + recognition as ONNX models; 2026-10-20): the same model family as
    PaddleOcrEngine without the PaddlePaddle install (few files: the scratch inode quota is nearly full).
    Lives in its own venv (.venv-ocr), like PaddleOCR."""

    def __init__(self, **kw):
        from rapidocr import RapidOCR
        self.ocr = RapidOCR(**({"params": kw} if kw else {}))
        self.name = "rapidocr"
        self.args = dict(kw)

    def __call__(self, image_path: str | Path | bytes) -> list[OcrLine]:
        r = self.ocr(image_path if isinstance(image_path, bytes) else str(image_path))
        boxes, txts, scores = getattr(r, "boxes", None), getattr(r, "txts", None), getattr(r, "scores", None)
        if boxes is None or txts is None:
            return []
        out = []
        for q, t, sc in zip(boxes, txts, scores if scores is not None else [1.0] * len(txts)):
            xs, ys = [float(p[0]) for p in q], [float(p[1]) for p in q]
            out.append(OcrLine(str(t), (min(xs), min(ys), max(xs), max(ys)), float(sc)))
        return out


def _as_dict(r) -> dict:
    """PaddleOCR 3.x results are dict-like (OCRResult); older ones expose .json = {"res": {...}}."""
    if isinstance(r, dict) and "rec_texts" in r:
        return r
    try:
        d = dict(r)
        if "rec_texts" in d:
            return d
    except Exception:
        pass
    j = getattr(r, "json", None)
    j = j() if callable(j) else j
    if isinstance(j, dict):
        return j.get("res", j)
    raise TypeError(f"unrecognized PaddleOCR result type {type(r)!r}")


def _seq(x) -> list:
    return [] if x is None else list(x)        # lists or numpy arrays (no truth-value test on arrays)


def paddle_lines(r) -> list[OcrLine]:
    """rec_texts / rec_scores (lists) and rec_boxes ([n, 4] left, top, right, bottom; numpy), else rec_polys."""
    d = _as_dict(r)
    texts, scores, boxes = _seq(d.get("rec_texts")), _seq(d.get("rec_scores")), _seq(d.get("rec_boxes"))
    if len(boxes) != len(texts):
        boxes = [[min(float(p[0]) for p in q), min(float(p[1]) for p in q), max(float(p[0]) for p in q),
                  max(float(p[1]) for p in q)] for q in _seq(d.get("rec_polys"))]
    return [OcrLine(str(t), tuple(float(v) for v in b), float(s)) for t, b, s in zip(texts, boxes, scores)]
