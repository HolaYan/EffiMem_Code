#!/bin/bash
# v11 (2026-10-29): the learned controller on Qwen3-VL-8B (dev 200, 8K), chained behind the label jobs:
#   label jobs (afterany) -> CPU job: train the predictor -> (afterok) four GPU jobs, one vLLM server each:
#     v11_main        16 runs: {fixed_batch, serial_gate, serial_ledger, joint} x {LongDocURL, MMLB, XL, ATM}
#     v11_ablation    20 runs: {relevance, no residual, no prefill term, always rewrite, no compact} x 4 benchmarks
#     v11_param_mmlb  16 runs: lambda / K / boundaries / beam / cost-bin / compact sweeps on MMLB
#     v11_param_atm   16 runs: the same sweeps on ATM
# Usage: LABEL_JOBS=a:b:c bash experiments/train_and_evaluate_learned_controllers.sh      (configs from experiments/generate_controller_configs.py)
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
SERVE1=configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml
ACCOUNT=${SB_ACCOUNT:?export SB_ACCOUNT=<slurm account>}
: "${LABEL_JOBS:?set LABEL_JOBS=jid:jid:... (the label-generation jobs the predictor waits for)}"
if [ "$DRY_RUN" = 1 ]; then
  echo "+ sbatch --parsable --account=$ACCOUNT --dependency=afterany:$LABEL_JOBS experiments/train_thumbnail_loss_predictor.sbatch"
  TRAIN=DRY
else
  TRAIN=$(sbatch --parsable --account="$ACCOUNT" --dependency=afterany:"$LABEL_JOBS" experiments/train_thumbnail_loss_predictor.sbatch)
  TRAIN=${TRAIN%%;*}
  printf '%s\t%s\t%s\n' "$(date -Is)" "$TRAIN" "v11_train_pred (afterany:$LABEL_JOBS)" >> "$JOBS_LOG"
fi
echo "train job $TRAIN (afterany:$LABEL_JOBS)"
L=configs/runs/v11
SB_OVERRIDES=(--account="$ACCOUNT" --dependency=afterok:"$TRAIN")
submit v11_main 14:00:00 $(cat $L/main.list) "${SUBSET[@]}"
submit v11_ablation 18:00:00 $(cat $L/ablation.list) "${SUBSET[@]}"
submit v11_param_mmlb 12:00:00 $(cat $L/param_mmlb.list) "${SUBSET[@]}"
submit v11_param_atm 22:00:00 $(cat $L/param_atm.list) "${SUBSET[@]}"
