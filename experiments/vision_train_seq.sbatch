#!/bin/bash
#SBATCH --job-name=va-vision-seq
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/vision_seq_%j.log
# v10 (2026-10-28): several vision-LoRA trainings back to back on ONE L40S (one GPU allocation instead of one job per
# run, to spend less time in the queue). Usage:
#   sbatch experiments/vision_train_seq.sbatch <list file>
# Each non-comment line of the list file is one run_train argument line (see vagent.vision.run_train). A failing run
# is logged and the next one still starts; a run whose --out already holds adapter.pt is skipped (resubmit-safe).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 XDG_CACHE_HOME=${XDG_CACHE_HOME:-$HOME/.cache}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
LIST=$1
nvidia-smi -L
grep -v '^\s*#' "$LIST" | grep -v '^\s*$' | while read -r line; do
  out=$(echo "$line" | sed -n 's/.*--out \([^ ]*\).*/\1/p')
  if [ -n "$out" ] && [ -f "$out/adapter.pt" ]; then echo "# skip (adapter.pt exists): $line"; continue; fi
  echo "+ $(date -Is) run_train $line"
  # shellcheck disable=SC2086
  ${PYTHON:-.venv/bin/python} -m vagent.vision.run_train $line
  echo "# exit=$? $(date -Is) $out"
done
