#!/bin/bash
# v8 (2026-10-26): full-history reference run on the AndroTMem pred_train split (265 tasks) for label generation.
# v6_androtmem_full took 9.9 h for 200 dev tasks -> 14 h here.
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
SERVE1=configs/serve/qwen3vl8b_dev1_v2.yaml
submit v8_atm_full_pred_train ${TIME:-15:00:00} configs/runs/v8/labels/androtmem_full_pred_train.yaml \
  --set "concurrency_per_replica=$CONC"
