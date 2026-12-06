#!/bin/bash
# v12 (2026-11-08): adapted reader + learned controller (paper Figure-1 system check), one reader checkpoint per call.
# Stage 1 = Qwen3-VL-8B, checkpoints A (original) and C (mixed-history vision LoRA, atm2_C_merged), 8K, dev 200,
# AndroTMem + MMLB, controllers serial-gate and joint, compact rung = the pooled level (the interface the LoRA was
# trained on); B (full-history SFT) is the later training-attribution column. Chain per checkpoint:
#   [B/C only] reference runs (full history, pred_train split, the checkpoint's own weights)  -> (afterok)
#   label jobs: 4 AndroTMem shards + MMLB, vagent.labels.generate --compact pool                -> (afterany)
#   CPU: predictor of this checkpoint (experiments/train_checkpoint_pooled_loss_predictor.sbatch <ck>)            -> (afterok)
#   GPU: the four controller runs (+ the pooled H row on MMLB for B/C), configs/runs/v12/integration_<ck>.list
# Usage:  bash experiments/evaluate_checkpoint_controller_integration.sh <A|B|C>          (DRY_RUN=1 prints the commands)
#         REF_JOBS=jid:jid bash experiments/evaluate_checkpoint_controller_integration.sh C   # reference runs already submitted
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
CK=${1:?checkpoint A|B|C}
ACCOUNT=${SB_ACCOUNT:?export SB_ACCOUNT=<slurm account>}
case $CK in
  A) SERVE_EMB=configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml; SERVE_REF=configs/serve/qwen3vl8b_dev1_v2.yaml
     REF_ATM='runs/v8_androtmem_full_pred_train_*'; REF_MMLB='runs/v8_mmlb_full_pred_train_*'; EPS_PER_SHARD=0 ;;
  B|C) SERVE_EMB=configs/serve/qwen3vl8b_dev1_v9r2atm${CK}_embeds.yaml; SERVE_REF=configs/serve/qwen3vl8b_dev1_v9r2atm${CK}.yaml
     REF_ATM="runs/v12_atm_${CK}_full_pred_train_*"; REF_MMLB="runs/v12_mmlb_${CK}_full_pred_train_*"; EPS_PER_SHARD=40 ;;
  *) echo "checkpoint must be A, B or C"; exit 1 ;;
esac
log() { [ "$DRY_RUN" = 1 ] || printf '%s\t%s\t%s\n' "$(date -Is)" "$1" "$2" >> "$JOBS_LOG"; echo "  -> job $1 ($2)"; }
sb() { if [ "$DRY_RUN" = 1 ]; then echo "+ sbatch $*" >&2; echo DRY; else local j; j=$(sbatch --parsable "$@"); echo "${j%%;*}"; fi; }

# 1. reference runs (B / C): the checkpoint's full-history trajectories on the pred_train splits
REF_DEP=""
if [ "$CK" != A ]; then
  if [ -z "${REF_JOBS:-}" ]; then
    SERVE1=$SERVE_REF
    SB_OVERRIDES=(--account="$ACCOUNT")
    submit "v12_ref_${CK}_atm" 12:00:00 configs/runs/v12/labels/androtmem_full_pred_train_${CK}.yaml --set "concurrency_per_replica=$CONC"
    submit "v12_ref_${CK}_mmlb" 03:00:00 configs/runs/v12/labels/mmlb_full_pred_train_${CK}.yaml --set "concurrency_per_replica=$CONC"
    REF_JOBS=$([ "$DRY_RUN" = 1 ] && echo DRY:DRY || tail -2 "$JOBS_LOG" | cut -f2 | paste -sd: -)
  fi
  REF_DEP="--dependency=afterok:$REF_JOBS"
fi

# 2. labels through the pooled interface (every forward with a marker goes out as image_embeds; ref_emb baseline rows)
LABEL_JOBS=()
for i in 0 1 2 3; do
  args=(--calls-every 4 --max-slots 12 --shard $i/4 --compact pool --pool-scale 2)
  [ "$EPS_PER_SHARD" -gt 0 ] && args+=(--episodes "$EPS_PER_SHARD")
  j=$(LABEL_RUNS="$REF_ATM=runs/v12_labels_pool_${CK}_atm_s$i" sb --account="$ACCOUNT" --time=16:00:00 --job-name="va-v12_labels_${CK}_atm_s$i" \
        $REF_DEP scripts/slurm_labels.sbatch "$SERVE_EMB" "${args[@]}")
  log "$j" "v12_labels_pool_${CK}_atm_s$i (compact pool; ${REF_DEP:-no dependency})"; LABEL_JOBS+=("$j")
done
j=$(LABEL_RUNS="$REF_MMLB=runs/v12_labels_pool_${CK}_mmlb" sb --account="$ACCOUNT" --time=06:00:00 --job-name="va-v12_labels_${CK}_mmlb" \
      $REF_DEP scripts/slurm_labels.sbatch "$SERVE_EMB" --calls-every 3 --max-slots 16 --compact pool --pool-scale 2)
log "$j" "v12_labels_pool_${CK}_mmlb (compact pool; ${REF_DEP:-no dependency})"; LABEL_JOBS+=("$j")
DEP=$(IFS=:; echo "${LABEL_JOBS[*]}")

# 3. the checkpoint's predictor (CPU), then 4. the controller runs on one server
TRAIN=$(sb --account="$ACCOUNT" --dependency=afterany:"$DEP" experiments/train_checkpoint_pooled_loss_predictor.sbatch "$CK")
log "$TRAIN" "v12_train_pred_$CK (afterany:$DEP)"
SERVE1=$SERVE_EMB
SB_OVERRIDES=(--account="$ACCOUNT" --dependency=afterok:"$TRAIN")
EXTRA=()
[ "$CK" != A ] && EXTRA=(configs/runs/v12/integration/mmlb_${CK}_pool_kc.yaml)
submit "v12_integration_$CK" 12:00:00 $(cat configs/runs/v12/integration_${CK}.list) "${EXTRA[@]}" "${SUBSET[@]}"
