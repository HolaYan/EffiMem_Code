#!/bin/bash
#SBATCH --job-name=va-svqa_ocr
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/svqa_ocr_%j.log
# OCR of the SlideVQA pages svqa_signal.py uses (text record of slides without a text layer), RapidOCR on CPU.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export OMP_NUM_THREADS=2
.venv-ocr/bin/python experiments/svqa_ocr.py --workers 8 --threads 2 "$@"
