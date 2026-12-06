#!/bin/bash
#SBATCH --job-name=va-vision
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/vision_%j.log
# v9 (2026-10-27): compression-conditioned vision LoRA on Qwen3-VL-8B, one L40S.
#   sbatch experiments/vision_train.sbatch --data slidevqa --cond C --out runs/vision/svqa_C
#   sbatch experiments/vision_train.sbatch --data slidevqa --cond A --out runs/vision/svqa_A        # eval only
# All arguments go to vagent.vision.run_train (see its docstring).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 XDG_CACHE_HOME=${XDG_CACHE_HOME:-$HOME/.cache}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
nvidia-smi -L
echo "+ run_train $*"
${PYTHON:-.venv/bin/python} -m vagent.vision.run_train "$@"
