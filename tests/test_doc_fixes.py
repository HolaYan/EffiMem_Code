"""P0 doc-harness fixes: B1 list answers, B5/H1 page labels on images,
B6 documents without a text layer, S4 dataset switch for "Not answerable"."""
from __future__ import annotations

import json
import os
from pathlib import Path

from PIL import Image

from tests.conftest import make_pdf
from vagent.core.types import ToolCall
from vagent.envs.doc_env import DocEnv, DocStore, labeled_image
from vagent.profiling.registry import SegmentRegistry


def _image_only_pdf(path: Path, n_pages: int) -> None:
    """A 'scanned' PDF: every page is a picture, no text layer."""
    import pymupdf as fitz
    png = path.with_suffix(".png")
    Image.new("RGB", (300, 400), (200, 180, 160)).save(png)
    doc = fitz.open()
    for _ in range(n_pages):
        page = doc.new_page(width=300, height=400)
        page.insert_image(page.rect, filename=str(png))
    doc.save(path)


def _env(tmp_path, pdfs, **kw) -> DocEnv:
    store = DocStore(tmp_path / "cache")
    docs = [store.open_pdf(p, doc_id=p.name) for p in pdfs]
    media = tmp_path / "media"
    media.mkdir(exist_ok=True)
    env = DocEnv("ep", SegmentRegistry("ep"), media, docs, "q?", **kw)
    env.reset()
    return env


def _tool(env, name):
    return next((t for t in env.tools() if t.name == name), None)


def test_b1_list_answer_stays_a_list(tmp_path):
    make_pdf(tmp_path / "a.pdf", 3, "A")
    env = _env(tmp_path, [tmp_path / "a.pdf"])
    schema = _tool(env, "finish").params_schema["properties"]["answer"]
    assert {"type": "array", "items": {"type": "string"}} in schema["anyOf"]
    env.execute(ToolCall("finish", {"answer": ["Obaid Ali", "Roohi B. Obaid"]}))
    assert json.loads(env.prediction) == ["Obaid Ali", "Roohi B. Obaid"]   # not "Obaid AliRoohi B. Obaid"
    env2 = _env(tmp_path, [tmp_path / "a.pdf"])
    env2.execute(ToolCall("finish", {"answer": "42"}))
    assert env2.prediction == "42"


def test_b5_page_images_carry_their_physical_page_number(tmp_path):
    make_pdf(tmp_path / "a.pdf", 5, "A")
    env = _env(tmp_path, [tmp_path / "a.pdf"])
    obs = env.execute(ToolCall("view_pages", {"pages": [4]}))
    (img,) = obs.images
    raw = DocStore(tmp_path / "cache").open_pdf(tmp_path / "a.pdf").page_image(3)
    with Image.open(img.image_path) as lab, Image.open(raw) as r:
        assert lab.width == r.width and lab.height > r.height          # band added on top
        band = lab.crop((0, 0, lab.width, lab.height - r.height)).convert("L")
        assert band.getextrema()[0] < 100                              # text was drawn into the band
    assert "PHYSICAL" in _tool(env, "view_pages").description
    # the same page and label give the same file (prefix cache / ledger stay stable)
    assert os.path.samefile(labeled_image(raw, "page 4 of 5"), img.image_path)  # data/ may be a symlink
    crop = env.execute(ToolCall("crop_region", {"page": 2, "bbox": [0, 0, 500, 500]}))
    assert crop.images[0].image_path != str(raw)
    off = _env(tmp_path, [tmp_path / "a.pdf"], label_pages=False)
    assert off.execute(ToolCall("view_pages", {"pages": [4]})).images[0].image_path == str(raw)


def test_b6_no_text_layer_disables_search(tmp_path):
    _image_only_pdf(tmp_path / "scan.pdf", 3)
    make_pdf(tmp_path / "text.pdf", 3, "T")
    scan = _env(tmp_path, [tmp_path / "scan.pdf"])
    assert _tool(scan, "search_text") is None and scan.info["no_text_layer_docs"] == ["scan.pdf"]
    mixed = _env(tmp_path, [tmp_path / "scan.pdf", tmp_path / "text.pdf"])
    out = mixed.execute(ToolCall("search_text", {"query": "revenue"})).text
    assert "no text layer" in out and "scan.pdf" in out


def test_s4_unanswerable_switch(tmp_path):
    from vagent.core.prompts import DOC_AGENT, DOC_AGENT_ANSWERABLE
    make_pdf(tmp_path / "a.pdf", 2, "A")
    assert "Not answerable" in _tool(_env(tmp_path, [tmp_path / "a.pdf"]), "finish").description
    assert "Not answerable" not in _tool(_env(tmp_path, [tmp_path / "a.pdf"], allow_unanswerable=False),
                                         "finish").description
    assert "Not answerable" in DOC_AGENT and "Not answerable" not in DOC_AGENT_ANSWERABLE


def test_crop_bbox_maps_past_the_page_number_band(tmp_path):
    """2026-10-21: 0-1000 crop coordinates refer to the labeled image (band on top), not the raw page."""
    make_pdf(tmp_path / "a.pdf", 2, "A")
    env = _env(tmp_path, [tmp_path / "a.pdf"])
    d = next(iter(env.docs.values()))
    seen = []
    orig = d.crop_fn
    d.crop_fn = lambda i, box, out: (seen.append(box), orig(i, box, out))[1]
    with Image.open(d.page_image(0)) as im:
        w, h = im.size
    band = max(28, w // 28)
    y_page_top = round(1000 * band / (h + band))
    env.execute(ToolCall("crop_region", {"page": 1, "bbox": [0, y_page_top, 1000, 1000]}))
    x0, y0, x1, y1 = seen[-1]
    assert abs(y0) < 0.01 and y1 == 1.0
    obs = env.execute(ToolCall("crop_region", {"page": 1, "bbox": [0, 0, 1000, max(1, y_page_top - 5)]}))
    assert obs.is_error


def test_one_item_list_answer_is_unwrapped(tmp_path):
    make_pdf(tmp_path / "a.pdf", 2, "A")
    env = _env(tmp_path, [tmp_path / "a.pdf"])
    env.execute(ToolCall("finish", {"answer": ["SGD"]}))
    assert env.prediction == "SGD"


def test_longdocurl_integer_golds_with_units():
    from vagent.datasets.longdocurl import int_format
    assert int_format(42) == "Int" and int_format("42") == "Int"
    assert int_format("29%") == "Float" and int_format("$141936") == "Float"
    assert int_format("$567 thousand") == "Str"


def test_crop_guard_blocks_exact_repeats_and_nudges(tmp_path):
    """2026-10-23 (D1): crop loops; an exact repeat returns no image, the N-th crop of a page adds a reminder."""
    make_pdf(tmp_path / "a.pdf", 2, "A")
    env = _env(tmp_path, [tmp_path / "a.pdf"], crop_guard=3)
    crop = lambda page, box: env.execute(ToolCall("crop_region", {"page": page, "bbox": box}))
    assert len(crop(1, [0, 100, 500, 500]).images) == 1
    rep = crop(1, [0.0, 100.0, 500.0, 500.0])               # same box (floats from the harness)
    assert not rep.images and not rep.is_error and "step 1" in rep.text
    assert env.info["n_crop_repeats"] == 1
    assert "finish" not in crop(1, [0, 500, 500, 900]).text  # 2nd distinct crop of page 1
    third = crop(1, [500, 100, 1000, 500])
    assert len(third.images) == 1 and "crop number 3 of page 1" in third.text
    assert "crop number" not in crop(2, [0, 100, 500, 500]).text  # counted per page
    off = _env(tmp_path, [tmp_path / "a.pdf"])                     # default: off
    for _ in range(2):
        assert len(off.execute(ToolCall("crop_region", {"page": 1, "bbox": [0, 100, 500, 500]})).images) == 1


def test_progress_record_option(tmp_path):
    """2026-10-24: run option progress_record - every tool takes the agent's running `progress` record (required,
    optional on finish); it is removed before the tool runs and kept in env.info."""
    make_pdf(tmp_path / "a.pdf", 2, "A")
    env = _env(tmp_path, [tmp_path / "a.pdf"])
    assert all("progress" not in t.params_schema.get("properties", {}) for t in env.all_tools())   # default: off
    env = _env(tmp_path, [tmp_path / "a.pdf"])
    env.progress_record = True
    tools = {t.name: t for t in env.all_tools()}
    assert "progress" in tools["view_pages"].params_schema["required"]
    assert "progress" not in tools["finish"].params_schema.get("required", [])
    assert "progress" not in _tool(env, "view_pages").params_schema["properties"]   # env's own spec untouched
    obs = env.execute(ToolCall("view_pages", {"pages": [1], "progress": "read p1; remaining: answer"}))
    assert not obs.is_error and len(obs.images) == 1
    assert env.execute(ToolCall("view_pages", {"pages": [2]})).is_error            # record missing
    env.execute(ToolCall("finish", {"answer": "A"}))
    assert env.info["progress_record"] == ["read p1; remaining: answer", ""]
    assert env.done
