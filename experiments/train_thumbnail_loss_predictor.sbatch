#!/bin/bash
#SBATCH --job-name=va-v11_train_pred
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/v11_train_pred_%j.log
# v11 (2026-10-29): fit the signed-loss predictor d_psi and the residual J_omega on every label directory that exists
# (the label jobs may still be running / may have timed out with partial output: the trainer uses what is there and
# records the directories and counts in meta.json). Then write the predictor's report next to the weights.
#   sbatch --dependency=afterany:<label jobs> experiments/train_thumbnail_loss_predictor.sbatch [out dir]
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 XDG_CACHE_HOME=${XDG_CACHE_HOME:-$HOME/.cache} TOKENIZERS_PARALLELISM=false
OUT=${1:-runs/controller/pred_qwen3vl8b}
LABELS=()
for d in runs/v8_labels_mmlb runs/v8_labels_xldocbench runs/v11_labels_longdocurl runs/v11_labels_atm_s0 runs/v11_labels_atm_s1 runs/v11_labels_atm_s2; do
  [ -s "$d/labels.jsonl" ] && LABELS+=("$d")
done
echo "labels: ${LABELS[*]}"
for d in "${LABELS[@]}"; do echo "  $d: $(wc -l < "$d/labels.jsonl") rows"; done
.venv/bin/python -m vagent.controller.predictor train --labels "${LABELS[@]}" --out "$OUT" --epochs 80 --seed 0
echo "# exit=$? $(date -Is) $OUT"
