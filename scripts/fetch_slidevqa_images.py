#!/usr/bin/env python3
"""Fetch SlideVQA slide images from slidesharecdn using the image_urls in the QA annotations.

Saves <root>/images/<split>/<deck_name>/<NN>.jpg (NN = 1-based slide order, matching the
adapter's numeric sort). Some images 404 (removed decks); those land in
<root>/images/<split>_failures.csv. The gated HF dataset NTT-hil-insight/SlideVQA is the
complete fallback for missing images.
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


def fetch(client: httpx.Client, url: str, dest: Path) -> str | None:
    if dest.exists() and dest.stat().st_size > 0:
        return None
    last = None
    for attempt in range(3):
        try:
            r = client.get(url, follow_redirects=True)
            if r.status_code == 200 and r.content[:3] == b"\xff\xd8\xff":
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                return None
            last = f"HTTP {r.status_code}"
            if r.status_code == 404:
                return last  # gone for good, don't retry
        except Exception as e:
            last = repr(e)[:200]
        time.sleep(1.5 * (attempt + 1))
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/SlideVQA")
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-decks", type=int, default=None, help="only the first N decks of the split (file order)")
    args = ap.parse_args()
    root = Path(args.root)
    decks: dict[str, list[str]] = {}
    for line in open(root / "annotations" / "qa" / f"{args.split}.jsonl"):
        d = json.loads(line)
        if args.max_decks is not None and d["deck_name"] not in decks and len(decks) >= args.max_decks:
            continue
        decks.setdefault(d["deck_name"], d["image_urls"])
    jobs = []  # (deck, slide_no, url)
    for deck, urls in decks.items():
        (root / "images" / args.split / deck).mkdir(parents=True, exist_ok=True)
        for i, url in enumerate(urls, 1):
            jobs.append((deck, i, url))
    failures: list[tuple[str, int, str, str]] = []
    done = 0
    with httpx.Client(timeout=60, headers={"User-Agent": UA}) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(fetch, client, url,
                              root / "images" / args.split / deck / f"{i:02d}.jpg"): (deck, i, url)
                    for deck, i, url in jobs}
            for fut in as_completed(futs):
                deck, i, url = futs[fut]
                err = fut.result()
                done += 1
                if err:
                    failures.append((deck, i, url, err))
                if done % 500 == 0:
                    print(f"[{done}/{len(jobs)}] {len(failures)} failed", flush=True)
    with open(root / "images" / f"{args.split}_failures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["deck_name", "slide", "url", "error"])
        w.writerows(failures)
    print(f"done: {len(jobs) - len(failures)}/{len(jobs)} images, {len(failures)} failed "
          f"({len({d for d, *_ in failures})} decks affected)")


if __name__ == "__main__":
    main()
