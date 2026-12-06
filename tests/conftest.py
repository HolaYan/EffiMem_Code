"""Synthetic fixtures: small PDFs (MMLongBench-Doc layout), AndroTMem-format trajectories, a mock vLLM."""
from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from tests.mock_vllm import MockServer


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def mock_server():
    with MockServer(free_port()) as srv:
        yield srv


def make_pdf(path: Path, n_pages: int, tag: str) -> None:
    import pymupdf as fitz
    doc = fitz.open()
    for i in range(n_pages):
        page = doc.new_page(width=420, height=595)
        page.insert_text((40, 60), f"{tag} page {i + 1}", fontsize=18)
        page.insert_text((40, 100), f"The revenue growth in year {2000 + i} was {i * 7} percent.", fontsize=11)
        page.draw_rect(fitz.Rect(40, 140, 40 + 30 * (i + 1), 200), color=(0.1 * i % 1, 0.3, 0.6), fill=(0.2, 0.4, 0.1 * i % 1))
    doc.save(path)


@pytest.fixture
def mmlb_data(tmp_path) -> Path:
    root = tmp_path / "mmlb" / "data"
    (root / "documents").mkdir(parents=True)
    make_pdf(root / "documents" / "docA.pdf", 6, "Alpha")
    make_pdf(root / "documents" / "docB.pdf", 9, "Beta")
    samples = [
        {"doc_id": "docA.pdf", "doc_type": "Report", "question": "What is the answer?", "answer": "42",
         "evidence_pages": "[1]", "evidence_sources": "['Pure-text (Plain-text)']", "answer_format": "Int"},
        {"doc_id": "docB.pdf", "doc_type": "Report", "question": "What was the growth?", "answer": "7",
         "evidence_pages": "[2, 3]", "evidence_sources": "['Table']", "answer_format": "Int"},
        {"doc_id": "docA.pdf", "doc_type": "Report", "question": "Who is the CEO?", "answer": "Not answerable",
         "evidence_pages": "[]", "evidence_sources": "[]", "answer_format": "None"},
    ]
    (root / "samples.json").write_text(json.dumps(samples))
    return root


def make_screen(path: Path, color, text: str, size=(540, 1170)) -> None:
    im = Image.new("RGB", size, color)
    d = ImageDraw.Draw(im)
    d.rectangle([200, 520, 340, 650], fill=(255, 255, 255))
    d.text((30, 30), text, fill=(0, 0, 0))
    im.save(path)


@pytest.fixture
def androtmem_data(tmp_path) -> dict:
    root = tmp_path / "atm"
    (root / "images").mkdir(parents=True)
    tasks = []
    for t in range(2):
        steps = []
        n = 4 + t
        for k in range(n):
            name = f"t{t}_s{k}.png"
            # t1: two identical screens in a row (an action that did not change the UI)
            color = (40 * k % 255, 90, 150) if not (t == 1 and k == 2) else (40 * 1 % 255, 90, 150)
            make_screen(root / "images" / name, color, f"task {t} step {k if not (t == 1 and k == 2) else 1}")
            action = {"action": "tap", "x": 270, "y": 585, "bbox": [200, 520, 340, 650], "value": "", "direction": ""}
            if k == n - 1:
                action = {"action": "FINISH", "bbox": []}
            steps.append({"step_index": k, "image_name": name, "actionForm": action,
                          "extra_info": {"status": ([{"content_en": "[finish] done"}] if k == n - 1 else []),
                                         "links": ([{"source": 0, "relation": "context_use", "is_critical": True}] if k == n - 1 else [])}})
        tasks.append({"task_id": f"T{t}", "instruction_en": f"Do task number {t} in the app.", "steps": steps,
                      "primary_intent": "Lookup"})
    gt = root / "gt.jsonl"
    gt.write_text("\n".join(json.dumps(x) for x in tasks))
    return {"gt_file": str(gt), "image_root": str(root / "images")}


def base_cfg(mock_url: str, dataset: dict, tmp_path: Path, **over) -> dict:
    from vagent.config import RUN_DEFAULTS, _deep_merge
    cfg = _deep_merge(RUN_DEFAULTS, {
        "name": "test", "output_root": str(tmp_path / "runs"),
        "serve": {"model": "mock", "served_model_name": "mock", "replica_urls": [mock_url],
                  "vision": {"patch_size": 16, "merge_size": 2}, "coord_system": "rel1000",
                  "mm_processor_kwargs": {"max_pixels": 1003520, "min_pixels": 3136}},
        "dataset": dataset, "counter": {"type": "approx"}, "concurrency_per_replica": 2,
        "profiling": {"metrics_interval_s": 0.5},
    })
    return _deep_merge(cfg, over)
