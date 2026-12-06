#!/bin/bash
#SBATCH --job-name=va-svqa_ocr_hf
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/svqa_ocr_hf_%j.log
# OCR of the SlideVQA HF pages the PVM run trains / evaluates on (run_train --n-train 1000 --n-eval 100, seed 0):
# page bytes to one pickle (main venv, pyarrow), RapidOCR from it (.venv-ocr), pickle removed after.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export OMP_NUM_THREADS=2
PKL=${TMPDIR:-/tmp}/svqa_hf_pages_${SLURM_JOB_ID}.pkl
SPEC=${SPEC:-train:1000,val:100}
OUT=${OUT:-data/ocr_cache/slidevqa_hf_rapidocr.json}
.venv/bin/python experiments/svqa_ocr.py --root data/SlideVQA/hf --dump-hf "$SPEC" --pages-pkl "$PKL"
.venv-ocr/bin/python experiments/svqa_ocr.py --pages-pkl "$PKL" --out "$OUT" --workers 16 --threads 2
rm -f "$PKL"
