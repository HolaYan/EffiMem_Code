#!/usr/bin/env python3
"""Fetch XL-DocBench source PDFs (the HF repo ships only metadata + QA).

Reads data/documents.jsonl (fields: document_id, url, file_size_bytes) and downloads each
PDF to <root>/documents/<document_id>.pdf. Failures go to <root>/download_failures.csv;
re-running is idempotent (existing non-empty files are skipped).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

UA = "Mozilla/5.0 (X11; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0"
# browser-like headers: several hosts answered 403 to the bare User-Agent (2026-09-29 run: 40 of 86 failures)
HEADERS = {"User-Agent": UA, "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
           "Accept-Language": "en-US,en;q=0.9"}
ATTEMPTS = 3


def fetch_one(client: httpx.Client, row: dict, out_dir: Path) -> tuple[str, str | None]:
    did, url = row["document_id"], row["url"]
    dest = out_dir / f"{did}.pdf"
    if dest.exists() and dest.stat().st_size > 1024:
        return did, None
    last = None
    for attempt in range(ATTEMPTS):
        try:
            r = client.get(url, follow_redirects=True)
            if r.status_code != 200:
                last = f"HTTP {r.status_code}"
                if r.status_code == 404:
                    return did, last                       # gone for good
                # 202 = the host is still preparing the file (16 failures in the first run): wait longer
                time.sleep((20 if r.status_code == 202 else 2) * (attempt + 1))
                continue
            body = r.content
            if not body.startswith(b"%PDF"):
                last = f"not a PDF (content-type={r.headers.get('content-type')}, {len(body)} bytes)"
                time.sleep(2 * (attempt + 1))
                continue
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.rename(dest)
            expect = row.get("file_size_bytes")
            if expect and abs(len(body) - expect) > max(0.2 * expect, 1 << 20):
                return did, f"size mismatch: got {len(body)}, metadata says {expect} (kept anyway)"
            return did, None
        except Exception as e:
            last = repr(e)[:200]
            time.sleep(2 * (attempt + 1))
    return did, last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/XL-DocBench")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--attempts", type=int, default=3)
    args = ap.parse_args()
    global ATTEMPTS
    ATTEMPTS = args.attempts
    root = Path(args.root)
    out_dir = root / "documents"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(root / "data" / "documents.jsonl")]
    failures: list[tuple[str, str]] = []
    with httpx.Client(timeout=120, headers=HEADERS) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(fetch_one, client, r, out_dir): r["document_id"] for r in rows}
            for i, fut in enumerate(as_completed(futs), 1):
                did, err = fut.result()
                if err:
                    failures.append((did, err))
                    print(f"[{i}/{len(rows)}] {did}: {err}", flush=True)
                elif i % 25 == 0:
                    print(f"[{i}/{len(rows)}] ok so far, {len(failures)} failed", flush=True)
    with open(root / "download_failures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["document_id", "error"])
        w.writerows(failures)
    n_ok = len(rows) - len(failures)
    print(f"done: {n_ok}/{len(rows)} downloaded, {len(failures)} failed -> {root}/download_failures.csv")


if __name__ == "__main__":
    main()
