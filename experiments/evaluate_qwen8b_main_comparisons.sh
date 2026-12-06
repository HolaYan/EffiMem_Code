#!/bin/bash
# v9 (2026-10-27): condition-A arms of the paper's main table (Qwen3-VL-8B rows) under ONE serve config per pair
# (qwen3vl8b_dev1_v9[atm]A_embeds: 0.84 GPU memory, --enable-mm-embeds) with the v8 resource sampling (GPU peaks,
# resident KV, uncached tokens, whole-task time) and the nonzero placeholder cost.
#   AndroTMem: full (11 h) and InPlace 8K (6 h) as separate jobs; the pooled arm is job 21106668.
#   Documents: one job per benchmark, three arms back to back (full, InPlace kc, pooled kc).
# Reference = the *_A_full run of the same job family; compare with vagent.profiling.compare (--level task,
# --task-score score_first_finish for ATM) and vagent.profiling.resources --protocol first_finish.
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
C=(--set "concurrency_per_replica=$CONC")
SERVE1=configs/serve/qwen3vl8b_dev1_v9atmA_embeds.yaml
submit v9_atm_A_full 11:00:00 configs/runs/v9/atm_A_full.yaml "${SUBSET[@]}" "${C[@]}"
submit v9_atm_A_method_b8k 6:00:00 configs/runs/v9/atm_A_method_b8k.yaml "${SUBSET[@]}" "${C[@]}"
SERVE1=configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml
for ds in ${DATASETS:-mmlb longdocurl xldocbench}; do
  submit v9_${ds}_A 6:00:00 configs/runs/v9/${ds}_A_full.yaml configs/runs/v9/${ds}_A_method_kc.yaml configs/runs/v9/${ds}_A_pool_kc.yaml "${SUBSET[@]}" "${C[@]}"
done
