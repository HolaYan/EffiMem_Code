#!/bin/bash
#SBATCH --job-name=va-ocr-pre
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/ocr_precompute_%j.log
# OCR validation step 0 (docs/gui-ocr-workflow.md): OCR the probe sample's screenshots into a cache.
#   sbatch experiments/ocr_precompute.sbatch                                   # PP-OCRv5 server
#   OUT=data/ocr_cache/ppocrv5_mobile DET=PP-OCRv5_mobile_det REC=PP-OCRv5_mobile_rec sbatch ...   # mobile
# PaddleOCR lives in its own venv (OCR_VENV, default .venv-ocr): it is not a harness dependency.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
SCRATCH_DIR="${VAGENT_SCRATCH:-$PWD}"
export XDG_CACHE_HOME=$SCRATCH_DIR/.cache PADDLE_PDX_CACHE_HOME=$SCRATCH_DIR/.paddlex
: "${OCR_VENV:=.venv-ocr}" "${OUT:=data/ocr_cache/ppocrv5_server}" "${DET:=PP-OCRv5_server_det}" "${REC:=PP-OCRv5_server_rec}"
nvidia-smi -L
"$OCR_VENV/bin/python" experiments/ocr_precompute.py --out "$OUT" --det "$DET" --rec "$REC" \
  --device gpu:0 --limit 200 --shuffle --seed 0 "$@"
