#!/bin/bash
#SBATCH --job-name=va-v12_train_pred
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/v12_train_pred_%j.log
# v12 (2026-11-08): the signed-loss predictor of ONE reader checkpoint from its pooled-interface labels
# (vagent.labels.generate --compact pool on the checkpoint's own reference runs): AndroTMem shards + MMLB.
#   sbatch --dependency=afterany:<label jobs> experiments/train_checkpoint_pooled_loss_predictor.sbatch <A|B|C>
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} HF_HUB_OFFLINE=1 XDG_CACHE_HOME=${XDG_CACHE_HOME:-$HOME/.cache} TOKENIZERS_PARALLELISM=false
CK=${1:?checkpoint A|B|C}
OUT=runs/controller/pred_qwen3vl8b_pool_$CK
LABELS=()
for d in runs/v12_labels_pool_${CK}_atm_s0 runs/v12_labels_pool_${CK}_atm_s1 runs/v12_labels_pool_${CK}_atm_s2 runs/v12_labels_pool_${CK}_atm_s3 runs/v12_labels_pool_${CK}_mmlb; do
  [ -s "$d/labels.jsonl" ] && LABELS+=("$d")
done
echo "labels: ${LABELS[*]}"
for d in "${LABELS[@]}"; do echo "  $d: $(wc -l < "$d/labels.jsonl") rows"; done
.venv/bin/python -m vagent.controller.predictor train --labels "${LABELS[@]}" --out "$OUT" --epochs 80 --seed 0
echo "# exit=$? $(date -Is) $OUT"
