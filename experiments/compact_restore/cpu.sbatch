#!/bin/bash
#SBATCH --job-name=va-v13-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/v13_%x_%j.log
# v13 CPU steps (deck indices, LongDocURL-FT rendering, page dumps): `<python> <script> <args>`.
#   sbatch experiments/compact_restore/cpu.sbatch .venv/bin/python experiments/compact_restore/prep_slidevqa.py --root data/SlideVQA/hf
#   sbatch --cpus-per-task=16 experiments/compact_restore/cpu.sbatch .venv-ocr/bin/python experiments/svqa_ocr.py --pages-pkl ... --out ...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
echo "+ $*"
"$@"
