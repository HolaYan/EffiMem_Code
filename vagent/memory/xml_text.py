"""Verbatim screen text from Android UI-hierarchy XML.

AndroTMem ships, per gold step, the uiautomator XML of the screen (`image_xml`; inline in
merged_anno_new.jsonl). This module turns it into a short, verbatim text rendering of the screen - no model
call, nothing paraphrased - and measures how much of the screen that text can stand in for ("coverage").

  read_xml(value, root)      `image_xml` may be the XML itself or a path (relative to `root`); None if absent
  parse_nodes(xml)           every <node> with its attributes and box
  distill(xml, ...)          -> Distilled(text, n_nodes, n_chars, truncated, package, ...)
  coverage(xml, ...)         -> share of the screen's content area that the text can stand in for

Distillation keeps visible nodes that carry `text` or `content-desc`, drops exact duplicates, orders them
top-to-bottom / left-to-right, marks input fields and checked / selected state, and caps the length.

Coverage = text_area / (text_area + visual_area) on a coarse grid over the screen, where
  text_area   = union of boxes of nodes with text / content-desc
  visual_area = union of boxes of leaf nodes WITHOUT text whose class is visual (ImageView, WebView, video,
                map, canvas ...) or that are large (>= `large_frac` of the screen): content the XML cannot
                carry (photos, rendered web pages, charts).
A list of messages is high coverage; a product photo grid, a map or a WebView-only page is low. A screen
with no text at all has coverage 0. The thresholds are provisional; experiments/xml_precheck.py
measures the distribution before they are fixed.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path

NODE = re.compile(r"<node\b[^>]*?/?>", re.S)
ATTR = re.compile(r'([\w:-]+)="([^"]*)"')
BOUNDS = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")

VISUAL_CLASSES = ("ImageView", "ImageButton", "WebView", "SurfaceView", "TextureView", "VideoView",
                  "MapView", "Canvas", "GLSurfaceView", "PlayerView")
INPUT_CLASSES = ("EditText", "AutoCompleteTextView", "SearchView")


@dataclass
class Node:
    attrs: dict
    box: tuple[int, int, int, int]
    is_leaf: bool = True

    @property
    def text(self) -> str:
        return _clean(self.attrs.get("text", ""))

    @property
    def desc(self) -> str:
        return _clean(self.attrs.get("content-desc", ""))

    @property
    def cls(self) -> str:
        return self.attrs.get("class", "") or ""

    @property
    def area(self) -> int:
        x0, y0, x1, y1 = self.box
        return max(0, x1 - x0) * max(0, y1 - y0)

    def flag(self, name: str) -> bool:
        return str(self.attrs.get(name, "")).lower() == "true"


@dataclass
class Distilled:
    text: str
    n_nodes: int = 0           # text-bearing visible nodes kept (before the length cap)
    n_chars: int = 0           # len(text)
    truncated: bool = False
    package: str = ""
    screen: tuple[int, int] = (0, 0)
    lines: list[str] = field(default_factory=list)


def _clean(s: str) -> str:
    return " ".join(html.unescape(s or "").split())


def read_xml(value, root: str | Path | None = None) -> str | None:
    """`image_xml` as stored in the GT: the XML itself (AndroTMem's merged_anno_new.jsonl) or a file path
    relative to `root`. Returns the XML string, or None when absent / unreadable."""
    if value is None:
        return None
    s = str(value)
    if not s.strip():
        return None
    if s.lstrip().startswith("<"):
        return s
    if len(s) > 1024 or "\n" in s:  # not a plausible path, and not XML either
        return None
    p = Path(s)
    if root is not None and not p.is_absolute():
        p = Path(root) / p
    try:
        return p.read_text(errors="ignore") if p.is_file() else None
    except OSError:
        return None


def parse_nodes(xml: str | None) -> list[Node]:
    """All <node> elements with a valid box. `is_leaf` = no <node> opened before this one is closed."""
    if not xml:
        return []
    out: list[Node] = []
    matches = list(NODE.finditer(xml))
    for k, m in enumerate(matches):
        tag = m.group(0)
        a = {key: val for key, val in ATTR.findall(tag)}
        b = BOUNDS.search(a.get("bounds", ""))
        if not b:
            continue
        box = tuple(map(int, b.groups()))
        if tag.rstrip().endswith("/>"):
            leaf = True
        else:  # open tag: a leaf iff the next tag after it closes it
            nxt = xml.find("<", m.end())
            leaf = nxt >= 0 and xml.startswith("</node", nxt)
        out.append(Node(a, box, leaf))
    return out


def screen_size(nodes: list[Node], size: tuple[int, int] | None = None) -> tuple[int, int]:
    """Screen size: given, else the root node's box (uiautomator dumps start with the full-screen root),
    else the extent of all boxes (which off-screen nodes in scrolled lists can overstate)."""
    if size and size[0] > 0 and size[1] > 0:
        return int(size[0]), int(size[1])
    if nodes:
        x0, y0, x1, y1 = nodes[0].box
        if x0 <= 0 and y0 <= 0 and x1 > 0 and y1 > 0:
            return x1, y1
    w = max((n.box[2] for n in nodes), default=0)
    h = max((n.box[3] for n in nodes), default=0)
    return w, h


def _visible(n: Node, W: int, H: int) -> bool:
    if str(n.attrs.get("visible-to-user", "true")).lower() == "false":
        return False
    x0, y0, x1, y1 = n.box
    if x1 <= x0 or y1 <= y0:
        return False
    if W and H and (x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H):
        return False
    return True


def _line(n: Node) -> str:
    t, d = n.text, n.desc
    body = t if t else d
    if t and d and d != t and d not in t:
        body = f"{t} ({d})"
    if any(c in n.cls for c in INPUT_CLASSES):
        body = f"[input] {body}"
    marks = [m for m, on in (("checked", n.flag("checkable") and n.flag("checked")), ("selected", n.flag("selected")))
             if on]
    if marks:
        body += " [" + ", ".join(marks) + "]"
    return body


def distill(xml: str | None, max_chars: int = 1000, size: tuple[int, int] | None = None,
            with_package: bool = True) -> Distilled:
    """Verbatim visible text of one screen, one element per line, top-to-bottom / left-to-right."""
    nodes = parse_nodes(xml)
    W, H = screen_size(nodes, size)
    pkg = ""
    for n in nodes:
        if n.attrs.get("package"):
            pkg = n.attrs["package"]
            break
    keep: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    for n in nodes:
        if not (n.text or n.desc) or not _visible(n, W, H):
            continue
        ln = _line(n)
        if ln in seen:
            continue
        seen.add(ln)
        keep.append((n.box[1], n.box[0], ln))
    keep.sort(key=lambda x: (x[0], x[1]))
    lines = [ln for _y, _x, ln in keep]
    if not lines:  # nothing visible to read (e.g. a WebView-only page): no text, not just the app name
        return Distilled(text="", package=pkg, screen=(W, H))
    head = [f"app: {pkg}"] if (with_package and pkg) else []
    out, used, truncated = [], 0, False
    for ln in head + lines:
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
    return Distilled(text=text, n_nodes=len(lines), n_chars=len(text), truncated=truncated, package=pkg,
                     screen=(W, H), lines=lines)


def coverage(xml: str | None, size: tuple[int, int] | None = None, grid: tuple[int, int] = (36, 72),
             large_frac: float = 0.05) -> float:
    """Share of the screen's content (text + visual-only regions) that the XML text can stand in for."""
    d = coverage_detail(xml, size, grid, large_frac)
    return d["coverage"]


def coverage_detail(xml: str | None, size: tuple[int, int] | None = None, grid: tuple[int, int] = (36, 72),
                    large_frac: float = 0.05) -> dict:
    nodes = parse_nodes(xml)
    W, H = screen_size(nodes, size)
    if not nodes or W <= 0 or H <= 0:
        return {"coverage": 0.0, "text_area": 0.0, "visual_area": 0.0, "screen": [W, H], "n_nodes": len(nodes)}
    gx, gy = grid
    text_cells: set[tuple[int, int]] = set()
    vis_cells: set[tuple[int, int]] = set()
    screen_area = W * H

    def cells(box):
        x0, y0, x1, y1 = box
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return
        i0, i1 = int(x0 * gx / W), max(int(x0 * gx / W), int((x1 - 1) * gx / W))
        j0, j1 = int(y0 * gy / H), max(int(y0 * gy / H), int((y1 - 1) * gy / H))
        for i in range(i0, min(i1, gx - 1) + 1):
            for j in range(j0, min(j1, gy - 1) + 1):
                yield (i, j)

    for n in nodes:
        if not _visible(n, W, H):
            continue
        if n.text or n.desc:
            text_cells.update(cells(n.box))
        elif n.is_leaf and (any(c in n.cls for c in VISUAL_CLASSES) or n.area >= large_frac * screen_area):
            vis_cells.update(cells(n.box))
    vis_cells -= text_cells  # a labelled image (content-desc) counts as text
    total = gx * gy
    ta, va = len(text_cells) / total, len(vis_cells) / total
    cov = ta / (ta + va) if (ta + va) > 0 else 0.0
    return {"coverage": cov, "text_area": ta, "visual_area": va, "screen": [W, H], "n_nodes": len(nodes)}
