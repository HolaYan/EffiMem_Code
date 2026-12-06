"""How redundant are the images an agent carries in its context? -> runs/<id>/image_redundancy.json

Needs the image files, so run it where the data lives (the cluster):

    python -m vagent.profiling.image_redundancy runs/<id> [runs/<id2> ...]
        [--threshold 6] [--grid 16] [--path-map /scratch/old=/scratch/new]

For every episode it reads the agent requests (requests/, via load_request), takes the images in
prompt order, and compares each image with the previous one (and with all earlier ones):

  near_dup            perceptual-hash distance <= threshold (default = profiling.phash_max_distance)
  exact_dup           byte-identical file
  unchanged_area      share of grid cells (grid x grid over a 256x256 grayscale copy) whose mean
                      absolute pixel difference is <= 8/255 -- patch-level redundancy, the part
                      a patch-dropping method could skip even when the screen did change

Token-weighted estimate (what a dedup policy could save): in each request, a history image that is
a near-duplicate of the image right after it carries no new information; its share of all history
image tokens is `near_dup_hist_image_token_share`. Image tokens per request are taken from the
ledger (hist_image + obs_current_image) and spread evenly over that request's images.

summary.json picks the summary up when run_summary is (re)computed.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from vagent.profiling.recorder import load_request

CELL_DIFF = 8.0


def _image_urls(req: dict) -> list[str]:
    urls = []
    for m in req.get("messages", []):
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    u = p.get("image_url")
                    urls.append(u.get("url") if isinstance(u, dict) else u)
    return [u for u in urls if u]


class _Images:
    """phash / bytes hash / small grayscale array per image, cached by URL."""

    def __init__(self, path_map: list[tuple[str, str]], run_dir: Path):
        self.path_map, self.run_dir = path_map, run_dir
        self.cache: dict[str, tuple | None] = {}
        self.missing: set[str] = set()

    def _bytes(self, url: str) -> bytes | None:
        if url.startswith("data:"):
            return base64.b64decode(url.split(",", 1)[1])
        p = url[len("file://"):] if url.startswith("file://") else url
        for old, new in self.path_map:
            if p.startswith(old):
                p = new + p[len(old):]
        path = Path(p)
        if not path.is_absolute():
            path = self.run_dir / path
        try:
            return path.read_bytes()
        except OSError:
            return None

    def get(self, url: str):
        if url not in self.cache:
            import imagehash
            from PIL import Image
            b = self._bytes(url)
            if b is None:
                self.missing.add(url)
                self.cache[url] = None
            else:
                im = Image.open(io.BytesIO(b)).convert("L")
                arr = np.asarray(im.resize((256, 256)), dtype=np.float32)
                self.cache[url] = (imagehash.phash(im), hashlib.sha1(b).hexdigest(), arr)
        return self.cache[url]


def _num(v) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if v != v else v  # NaN -> 0


def unchanged_area(a: np.ndarray, b: np.ndarray, grid: int) -> float:
    s = a.shape[0] // grid
    d = np.abs(a - b)[: s * grid, : s * grid].reshape(grid, s, grid, s).mean(axis=(1, 3))
    return float((d <= CELL_DIFF).mean())


def analyze_run(run_dir: str | Path, threshold: int | None = None, grid: int = 16,
                path_map: list[tuple[str, str]] | None = None, write: bool = True) -> dict:
    run_dir = Path(run_dir)
    import pandas as pd
    calls = pd.read_parquet(run_dir / "calls.parquet")
    calls = calls[calls["usage_id"] == "agent"] if "usage_id" in calls else calls
    if threshold is None:
        try:
            threshold = int(json.load(open(run_dir / "manifest.json"))["run"]["profiling"]["phash_max_distance"])
        except Exception:
            threshold = 6
    imgs = _Images(path_map or [], run_dir)
    per_ep = []
    tot = defaultdict(float)
    for eid, g in calls.sort_values("t_start").groupby("episode_id", sort=False):
        seq: list[str] = []  # distinct images in first-seen order across the episode
        for _, c in g.iterrows():
            rec = load_request(run_dir, c["call_id"], eid)
            if rec is None:
                continue
            urls = _image_urls(rec["request"])
            for u in urls:
                if u not in seq:
                    seq.append(u)
            # token-weighted: history images that are near-dups of the next image in this prompt
            n = len(urls)
            if n < 2:
                continue
            img_tok = _num(c.get("seg_tokens.hist_image")) + _num(c.get("seg_tokens.obs_current_image"))
            per_img = img_tok / n if n else 0.0
            for a, b in zip(urls[:-1], urls[1:]):
                ia, ib = imgs.get(a), imgs.get(b)
                tot["hist_img_tok"] += per_img
                if ia is not None and ib is not None and (ia[0] - ib[0]) <= threshold:
                    tot["dup_hist_img_tok"] += per_img
        # image-sequence statistics over the episode's distinct images
        ep = {"episode_id": eid, "n_images": len(seq), "pairs": 0, "near_dup": 0, "exact_dup": 0,
              "any_earlier_near_dup": 0, "unchanged_area": []}
        prev_feats = []
        for i, u in enumerate(seq):
            f = imgs.get(u)
            if f is None:
                prev_feats.append(None)
                continue
            if i > 0 and prev_feats[-1] is not None:
                pf = prev_feats[-1]
                ep["pairs"] += 1
                ep["near_dup"] += int((f[0] - pf[0]) <= threshold)
                ep["exact_dup"] += int(f[1] == pf[1])
                if f[2].shape == pf[2].shape:
                    ep["unchanged_area"].append(unchanged_area(pf[2], f[2], grid))
            if any(q is not None and (f[0] - q[0]) <= threshold for q in prev_feats):
                ep["any_earlier_near_dup"] += 1
            prev_feats.append(f)
        per_ep.append(ep)
    pairs = sum(e["pairs"] for e in per_ep)
    n_img = sum(e["n_images"] for e in per_ep)
    ua = [x for e in per_ep for x in e["unchanged_area"]]
    summary = {
        "threshold": threshold, "grid": grid, "n_episodes": len(per_ep), "n_images": n_img, "n_pairs": pairs,
        "near_dup_consecutive_rate": round(sum(e["near_dup"] for e in per_ep) / pairs, 4) if pairs else None,
        "exact_dup_consecutive_rate": round(sum(e["exact_dup"] for e in per_ep) / pairs, 4) if pairs else None,
        "any_earlier_near_dup_rate": round(sum(e["any_earlier_near_dup"] for e in per_ep) / n_img, 4) if n_img else None,
        "unchanged_area_mean": round(float(np.mean(ua)), 4) if ua else None,
        "unchanged_area_median": round(float(np.median(ua)), 4) if ua else None,
        "near_dup_hist_image_token_share": round(tot["dup_hist_img_tok"] / tot["hist_img_tok"], 4)
        if tot["hist_img_tok"] else None,
        "missing_files": len(imgs.missing),
    }
    for e in per_ep:
        u = e.pop("unchanged_area")
        e["unchanged_area_mean"] = round(float(np.mean(u)), 4) if u else None
    out = {"summary": summary, "per_episode": per_ep}
    if write:
        with open(run_dir / "image_redundancy.json", "w") as f:
            json.dump(out, f, indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="image redundancy in agent contexts")
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--threshold", type=int, default=None, help="phash distance (default: run's phash_max_distance)")
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--path-map", action="append", default=[], help="OLD=NEW prefix rewrite for image paths")
    args = ap.parse_args(argv)
    pm = [tuple(x.split("=", 1)) for x in args.path_map]
    for d in args.run_dirs:
        s = analyze_run(d, args.threshold, args.grid, pm)["summary"]
        print(Path(d).name, json.dumps(s))
        if s["missing_files"]:
            print(f"  WARNING: {s['missing_files']} image files not found (use --path-map?)")
        try:  # refresh summary.json so it includes this section
            from vagent.profiling.run_summary import summarize_run
            summarize_run(d)
        except Exception as e:
            print("  summary.json not refreshed:", repr(e)[:200])


if __name__ == "__main__":
    main()
