"""Candidate bank for history observations (v8, 2026-10-26; paper-draft controller_spec "Candidate and boundary
construction"). Shared by the label generator (vagent/labels) and the learned controller policy.

Every history observation image (a GUI screen, a document page or crop) has these renderings:
    img          the native image alone                      (the recorded image-only Full reference)
    img_text     the native image plus its source text        (Full+T; top of the new bank)
    thumb_text   a supported low-resolution copy plus the same text (compact visual candidate)
    text         the source text alone
    placeholder  a provenance placeholder
    short        legacy InPlace-H rung (first min_text_chars characters); not part of the new bank
Source text = the verbatim UI-XML text (GUI) or the PDF text layer (documents), rendered with the same templates
as hist_text (XML_NOTE / PDF_NOTE). A rendering is unavailable when its text source is empty (text, img_text and
thumb_text fall back to the image-only forms img / thumb). Native costs are the reader's own token counts: image
tokens from the processor's resize rule (Qwen smart_resize via the serve `vision` block), text and placeholder
tokens from the reader's tokenizer; markers and placeholders have positive cost. A legal transition never expands
native cost (lower or equal), so from img_text one may go to thumb_text, text or placeholder, etc.
v12 (2026-11-08): `compact: pool` renders thumb_text with the POOLED level of the training bank instead of a native
thumbnail: the image part is a marker PNG sized to the pooled grid (pool_scale 2 = tokens / 4, 4 = tokens / 16; see
vagent/vision/features.pooled_marker) and `marker_info` maps marker paths to (source, scale, grid) so the sender can
turn them into image_embeds (features.embed_messages). Images too small for the level have no thumb_text rendering.
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

from vagent.memory.history_images import PLACEHOLDER
from vagent.memory.history_text import PDF_NOTE, PDF_SHORT, XML_NOTE, XML_SHORT

REPS = ("img", "img_text", "thumb_text", "text", "placeholder")
LEGACY_REPS = ("short",)
THUMB_SCALE = 0.5   # of the model-input size (as hist_text_thumb kept_scale): about a quarter of the tokens
COMPACTS = ("thumb", "pool")


def _url_path(url: str) -> str:
    return url[len("file://"):] if url.startswith("file://") else url


class Bank:
    def __init__(self, vision: dict | None, count_text, thumb_dir: str | Path, thumb_scale: float = THUMB_SCALE,
                 compact: str = "thumb", pool_scale: int = 2):
        v = {"patch_size": 16, "merge_size": 2, "min_pixels": 3136, "max_pixels": 1003520, **(vision or {})}
        self.vision, self.count_text, self.thumb_scale = v, count_text, float(thumb_scale)
        if compact not in COMPACTS:
            raise ValueError(f"Bank.compact must be one of {COMPACTS}, got {compact!r}")
        if compact == "pool" and int(pool_scale) not in (2, 4):
            raise ValueError("Bank.pool_scale must be 2 (pool2) or 4 (pool4)")
        self.compact, self.pool_scale = compact, int(pool_scale)
        self.marker_info: dict[str, tuple[str, int, tuple]] = {}   # marker path -> (source image path, scale, grid)
        self.thumb_dir = Path(thumb_dir)
        self._img_tok: dict[str, int] = {}
        self._thumb: dict[str, tuple[str, int]] = {}
        self._txt_tok: dict[str, int] = {}
        self._lock = threading.Lock()
        self.placeholder_tokens = self.text_tokens(PLACEHOLDER)

    # ---- costs ------------------------------------------------------------------------------------
    def img_tokens(self, url: str) -> int:
        path = _url_path(url)
        if path not in self._img_tok:
            from PIL import Image

            from vagent.core.vision import image_tokens_for
            try:
                with Image.open(path) as im:
                    w, h = im.size
                n = int(image_tokens_for(self.vision, w, h))  # v10: `counter: hf` for non-Qwen readers
            except Exception:
                n = 0
            self._img_tok[path] = n
        return self._img_tok[path]

    def text_tokens(self, text: str) -> int:
        if text not in self._txt_tok:
            self._txt_tok[text] = int(self.count_text(text))
        return self._txt_tok[text]

    def thumb(self, url: str) -> tuple[str, int]:
        """(file URL of the compact rendering, its visual tokens). Rendered once per source image, cached on disk.
        compact: pool -> the pooled marker; (None, 0) when the image is too small for the level."""
        path = _url_path(url)
        with self._lock:
            if path in self._thumb:
                return self._thumb[path]
        if self.compact == "pool":
            from vagent.vision.features import pooled_marker
            self.thumb_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha1(f"{path}:pool{self.pool_scale}".encode()).hexdigest()[:16]
            dst = self.thumb_dir / f"pool{self.pool_scale}_{key}.png"
            g = pooled_marker(path, self.pool_scale, self.vision, dst)
            out = (None, 0) if g is None else (Path(dst).resolve().as_uri(), self.img_tokens(str(dst)))
            with self._lock:
                self._thumb[path] = out
                if g is not None:
                    self.marker_info[str(Path(dst).resolve())] = (str(Path(path).resolve()), self.pool_scale, g)
            return out
        from PIL import Image

        from vagent.core.vision import smart_resize
        v = self.vision
        self.thumb_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1(f"{path}:{self.thumb_scale}".encode()).hexdigest()[:16]
        dst = self.thumb_dir / f"thumb_{key}.png"
        if not dst.exists():
            with Image.open(path) as im:
                w, h = im.size
                rh, rw = smart_resize(h, w, v["patch_size"] * v["merge_size"], v["min_pixels"], v["max_pixels"])
                tw, th = max(1, round(rw * self.thumb_scale)), max(1, round(rh * self.thumb_scale))
                tmp = dst.with_suffix(".tmp.png")
                im.convert("RGB").resize((tw, th), Image.LANCZOS).save(tmp)
                tmp.replace(dst)
        out = (Path(dst).resolve().as_uri(), self.img_tokens(str(dst)))
        with self._lock:
            self._thumb[path] = out
        return out

    # ---- renderings -----------------------------------------------------------------------------
    def available(self, rep: str, text: str | None, url: str | None = None) -> bool:
        if rep == "thumb_text" and url is not None and self.thumb(url)[0] is None:
            return False   # compact: pool - no pooled level for this image
        return rep in ("img", "placeholder") or (rep in ("img_text", "thumb_text", "text", "short") and bool(text))

    def render(self, rep: str, url: str, text: str | None, short: str | None = None) -> list[dict]:
        """OpenAI content parts for one history image shown as `rep` (text/short: the formatted notes)."""
        if rep == "img":
            return [{"type": "image_url", "image_url": {"url": url}}]
        if rep == "placeholder":
            return [{"type": "text", "text": PLACEHOLDER}]
        if rep == "text":
            return [{"type": "text", "text": text}] if text else [{"type": "text", "text": PLACEHOLDER}]
        if rep == "short":
            return [{"type": "text", "text": short}] if short else [{"type": "text", "text": PLACEHOLDER}]
        if rep == "img_text":
            return [{"type": "image_url", "image_url": {"url": url}}] + ([{"type": "text", "text": text}] if text else [])
        if rep == "thumb_text":
            turl, _ = self.thumb(url)
            if turl is None:
                raise ValueError(f"no compact rendering for {url} (pooled level too small)")
            return [{"type": "image_url", "image_url": {"url": turl}}] + ([{"type": "text", "text": text}] if text else [])
        raise ValueError(f"unknown rep {rep!r}")

    def cost(self, rep: str, url: str, text: str | None, short: str | None = None) -> int:
        """Native tokens of the rendering (image tokens + text tokens; the chat template's own per-part
        overhead is the same for every rep and left out)."""
        tt = self.text_tokens(text) if text else 0
        if rep == "img":
            return self.img_tokens(url)
        if rep == "placeholder":
            return self.placeholder_tokens
        if rep == "text":
            return tt if text else self.placeholder_tokens
        if rep == "short":
            return self.text_tokens(short) if short else self.placeholder_tokens
        if rep == "img_text":
            return self.img_tokens(url) + tt
        if rep == "thumb_text":
            return self.thumb(url)[1] + tt
        raise ValueError(f"unknown rep {rep!r}")

    def legal_moves(self, cur: str, url: str, text: str | None) -> list[str]:
        """Reps reachable from `cur`: available, different, and not more expensive (non-expanding)."""
        c0 = self.cost(cur, url, text)
        out = []
        for r in REPS:
            if r == cur or r == "img" or not self.available(r, text, url):
                continue
            if r == "img_text" and cur != "img":
                continue   # img_text is the top of the bank; only the legacy image-only state may add text
            if self.cost(r, url, text) <= c0:
                out.append(r)
        return out


def gui_notes(xml: str | None, step: int, xml_max_chars: int, min_text_chars: int) -> tuple[str | None, str | None]:
    """(text note, short note) of a GUI screen from its UI XML; None when the XML has no text."""
    from vagent.memory.xml_text import distill
    if not xml:
        return None, None
    full = distill(xml, max_chars=xml_max_chars).text
    short = distill(xml, max_chars=min_text_chars).text
    return (XML_NOTE.format(step=step, text=full) if full else None,
            XML_SHORT.format(step=step, text=short) if short else None)


def doc_notes(doc, doc_id: str, page: int, crop, step: int, xml_max_chars: int, min_text_chars: int) -> tuple[str | None, str | None]:
    """(text note, short note) of a document page / crop from the PDF text layer."""
    from vagent.memory.pdf_text import page_raw_text, text_distill
    if doc is None:
        return None, None
    raw = page_raw_text(doc, int(page), crop)
    where = f"{doc_id} page {page}" + (" (crop)" if crop is not None else "")
    full = text_distill(raw, max_chars=xml_max_chars).text
    short = text_distill(raw, max_chars=min_text_chars).text
    return (PDF_NOTE.format(where=where, step=step, text=full) if full else None,
            PDF_SHORT.format(where=where, step=step, text=short) if short else None)
