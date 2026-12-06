#!/usr/bin/env bash
# Download benchmark data into data/ (paths match configs/datasets/*.yaml). Needs `huggingface-cli`
# (pip install -U huggingface_hub) and, for gated sets, `huggingface-cli login`.
# Verified against the real repos on 2026-09-29.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data

# MMLongBench-Doc: the GitHub repo ships everything (data/samples.json + all 135 PDFs in
# data/documents/). The HF mirror (yubo2333/MMLongBench-Doc) is not needed.
if [ ! -d data/MMLongBench-Doc ]; then
  git clone --depth 1 https://github.com/mayubo2333/MMLongBench-Doc data/MMLongBench-Doc
fi

# AndroTMem-Bench (gated:auto - needs `huggingface-cli login`).
# GT = merged_anno_new.jsonl (1014 tasks, XML inline); screenshots in imgs.zip.
huggingface-cli download CVC2233/AndroTMem-Bench --repo-type dataset --local-dir data/AndroTMem-Bench
if [ ! -d data/AndroTMem-Bench/imgs ]; then
  echo ">> unzipping AndroTMem screenshots (flat imgs/<uuid>.png; skips __MACOSX junk)"
  python - <<'PY'
import zipfile
z = zipfile.ZipFile("data/AndroTMem-Bench/imgs.zip")
members = [n for n in z.namelist() if n.startswith("imgs/") and not n.endswith("/")]
z.extractall("data/AndroTMem-Bench", members=members)
print("extracted", len(members))
PY
fi

# XL-DocBench: HF repo has metadata + QA + official evaluate.py only; PDFs are fetched
# from the source urls in data/documents.jsonl (some hosts 403/404: see download_failures.csv).
huggingface-cli download anonymous12123/XL-DocBench --repo-type dataset --local-dir data/XL-DocBench
python scripts/fetch_xldocbench_pdfs.py

# SlideVQA: annotations + official evaluate.py from GitHub; test images from slidesharecdn
# (~15/400 test decks are gone from the CDN -> images/test_failures.csv). The complete images
# are on HF (NTT-hil-insight/SlideVQA, gated: accept the terms in the browser first).
if [ ! -d data/SlideVQA/annotations ]; then
  git clone --depth 1 https://github.com/nttmdlab-nlp/SlideVQA data/_slidevqa_gh
  mkdir -p data/SlideVQA
  cp -r data/_slidevqa_gh/annotations data/SlideVQA/
  cp data/_slidevqa_gh/evaluate.py data/SlideVQA/
  rm -rf data/_slidevqa_gh
fi
python scripts/fetch_slidevqa_images.py --split test
