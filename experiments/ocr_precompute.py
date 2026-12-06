"""OCR validation (docs/gui-ocr-workflow.md) step 0: OCR every screenshot of the probe sample, once.

    python experiments/ocr_precompute.py --out data/ocr_cache/ppocrv5_server \
        --limit 200 --shuffle --seed 0 [--det PP-OCRv5_server_det --rec PP-OCRv5_server_rec] [--device gpu:0]

One JSON file per task (<out>/<task_id>.json): per gold step position the recognized lines (text, box, score),
the screenshot size and the OCR time. The harness reads it (hist_text text_source: ocr); the quality check
(ocr_quality.py) compares it with the XML. Missing / empty screenshots are skipped (ReplayEnv AUTO_PASSes them).
Same sample flags as the probe runs (experiments/common.sh: shuffle, seed 0, limit 200). Existing task
files with the same engine settings are skipped (resume). <out>/summary.json: time per screenshot.

Needs PaddleOCR 3.x (+ paddlepaddle / paddlepaddle-gpu) - best in its own venv, the harness does not import it.
--engine module:function swaps in another engine (a callable image_path -> [OcrLine]; tests use a fake one).
"""
from __future__ import annotations

import argparse
import importlib
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from vagent.config import load_yaml  # noqa: E402
from vagent.datasets import get_adapter  # noqa: E402
from vagent.memory.ocr_text import PaddleOcrEngine, save_task, task_file  # noqa: E402


def gold_steps(task: dict) -> list[dict]:
    """ReplayEnv's order: the index is the `gold_pos` the policy looks entries up by."""
    return [s for s in task.get("steps", []) if s.get("step_index") is not None]


def ocr_task(engine, task: dict, image_root: str | Path) -> dict:
    from PIL import Image
    out = {}
    for pos, st in enumerate(gold_steps(task)):
        p = Path(image_root) / st.get("image_name", "")
        if not st.get("image_name") or not p.exists() or p.stat().st_size == 0:
            continue
        with Image.open(p) as im:
            size = list(im.size)
        t0 = time.time()
        lines = engine(p)
        out[pos] = {"image_name": st["image_name"], "size": size, "lines": lines, "t_s": time.time() - t0}
    return out


def make_engine(a):
    if a.engine == "paddle":
        kw = {}
        if a.det_dir:
            kw["text_detection_model_dir"] = a.det_dir
        if a.rec_dir:
            kw["text_recognition_model_dir"] = a.rec_dir
        eng = PaddleOcrEngine(det=a.det, rec=a.rec, device=a.device, **kw)
        return eng, {"engine": eng.name, "args": {k: str(v) for k, v in eng.args.items()}}
    mod, _, fn = a.engine.partition(":")
    eng = getattr(importlib.import_module(mod), fn)()
    return eng, {"engine": a.engine}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="configs/datasets/androtmem.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", default="paddle", help="paddle | module:function")
    ap.add_argument("--det", default="PP-OCRv5_server_det")
    ap.add_argument("--rec", default="PP-OCRv5_server_rec")
    ap.add_argument("--det-dir", default=None, help="local model dir (no download)")
    ap.add_argument("--rec-dir", default=None)
    ap.add_argument("--device", default=None, help="e.g. gpu:0 / cpu (PaddleOCR default: GPU 0 if available)")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--ids", nargs="*", default=None)
    a = ap.parse_args(argv)

    ds = load_yaml(a.dataset)
    samples = get_adapter(ds, {"serve": {}}).load({"limit": a.limit, "seed": a.seed, "shuffle": a.shuffle, "ids": a.ids})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    engine, meta = make_engine(a)
    meta = {**meta, "device": a.device, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    todo = []
    for s in samples:
        p = task_file(out, s.id)
        if p.exists() and json.loads(p.read_text()).get("meta", {}).get("engine") == meta["engine"]:
            continue
        todo.append(s)
    print(f"{len(samples)} tasks in the sample, {len(todo)} to OCR -> {out} ({meta['engine']})", flush=True)
    t0, n = time.time(), 0
    for i, s in enumerate(todo):
        entries = ocr_task(engine, s.data, ds["image_root"])
        save_task(out, s.id, entries, meta)
        n += len(entries)
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            print(f"[{i + 1}/{len(todo)}] {n} screenshots, {time.time() - t0:.0f}s", flush=True)
    times, n_lines, n_scr = [], [], 0
    for s in samples:
        p = task_file(out, s.id)
        if p.exists():
            for e in json.loads(p.read_text())["entries"].values():
                times.append(e["t_s"])
                n_lines.append(len(e["lines"]))
                n_scr += 1
    q = sorted(times)
    summ = {"meta": meta, "n_tasks": len(samples), "n_screenshots": n_scr,
            "t_s_mean": statistics.mean(q) if q else None, "t_s_p50": q[len(q) // 2] if q else None,
            "t_s_p95": q[int(0.95 * (len(q) - 1))] if q else None,
            "lines_mean": statistics.mean(n_lines) if n_lines else None}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
