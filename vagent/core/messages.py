"""Segment -> OpenAI content conversion (shared by backends and policies)."""
from __future__ import annotations

from PIL import Image

from vagent.core.types import Segment
from vagent.core.vision import file_url, to_data_url


def image_url_for(seg: Segment, transport: str = "file") -> str:
    """file: file:// URL carrying the segment's path (ID-based matching; needs vLLM
    --allowed-local-media-path). data: inline base64 PNG (for remote servers)."""
    if transport == "data":
        with Image.open(seg.image_path) as im:
            return to_data_url(im)
    return file_url(seg.image_path)


def seg_to_part(seg: Segment, transport: str = "file") -> dict:
    if seg.is_image:
        return {"type": "image_url", "image_url": {"url": image_url_for(seg, transport)}}
    return {"type": "text", "text": seg.text or ""}


def segs_to_parts(segs: list[Segment], transport: str = "file") -> list[dict]:
    return [seg_to_part(s, transport) for s in segs if s.is_image or s.text]
