#!/bin/bash
#SBATCH --job-name=va-merge
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/merge_%j.log
# v9: merge a vision LoRA adapter into the base weights (CPU).  sbatch experiments/vision_merge.sbatch --adapter X --out Y
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 XDG_CACHE_HOME=${XDG_CACHE_HOME:-$HOME/.cache}
${PYTHON:-.venv/bin/python} -m vagent.vision.merge "$@"
