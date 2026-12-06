"""SegmentRegistry: every piece of content an env/policy emits is registered here (docs/agent-runtime-architecture.md §6.2 step 1).

The ledger later looks up request parts by ID (file path in the image URL), then by decoded-pixel
hash, then by perceptual hash + order alignment.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

from PIL import Image

from vagent.core.types import Segment
from vagent.core.vision import perceptual_hash, pixel_hash


@dataclass
class ImageEntry:
    seg: Segment
    seq: int
    path: str
    size: tuple[int, int]
    pixel_hash: str
    phash: object  # imagehash.ImageHash


@dataclass
class TextEntry:
    seg: Segment
    seq: int


@dataclass
class SegmentRegistry:
    episode_id: str
    images: list[ImageEntry] = field(default_factory=list)
    texts: list[TextEntry] = field(default_factory=list)
    by_id: dict[str, Segment] = field(default_factory=dict)
    current_step: int = 0
    _seq: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _img_cache: dict = field(default_factory=dict)  # path -> (size, pixel_hash, phash)

    def register(self, seg: Segment) -> Segment:
        with self._lock:
            if seg.id in self.by_id:
                raise ValueError(f"duplicate segment id {seg.id}")
            self._seq += 1
            self.by_id[seg.id] = seg
            if seg.is_image:
                from pathlib import Path
                path = str(Path(seg.image_path).resolve())
                if path not in self._img_cache:
                    with Image.open(path) as im:
                        im.load()
                        self._img_cache[path] = (im.size, pixel_hash(im), perceptual_hash(im))
                size, ph, pph = self._img_cache[path]
                seg.meta.setdefault("size", list(size))
                self.images.append(ImageEntry(seg, self._seq, path, size, ph, pph))
            elif seg.text:
                self.texts.append(TextEntry(seg, self._seq))
            return seg

    def set_step(self, step: int) -> None:
        self.current_step = step

    def snapshot(self) -> tuple[list[ImageEntry], list[TextEntry], int]:
        with self._lock:
            return list(self.images), list(self.texts), self.current_step

    def all_ids(self, max_step: int | None = None, kinds: set[str] | None = None) -> set[str]:
        return {s.id for s in self.by_id.values()
                if (max_step is None or s.step <= max_step) and (kinds is None or s.kind in kinds)}
