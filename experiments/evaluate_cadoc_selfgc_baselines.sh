#!/bin/bash
# v12 (2026-10-31): CADOC and Self-GC reproduced from their papers (configs/runs/v12/baselines), Qwen3-VL-8B, the same
# serve, dev subset and account as the other comparators. Images stay as in full history (both define no image handling).
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
SERVE1=configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml
B=configs/runs/v12/baselines
SB_OVERRIDES=(--account="${SB_ACCOUNT:?export SB_ACCOUNT=<slurm account>}")
submit v12_baselines_docs 20:00:00 $B/longdocurl_cadoc.yaml $B/mmlb_cadoc.yaml $B/xldocbench_cadoc.yaml \
  $B/longdocurl_selfgc.yaml $B/mmlb_selfgc.yaml $B/xldocbench_selfgc.yaml "${SUBSET[@]}"
submit v12_cadoc_atm 16:00:00 $B/atm_cadoc.yaml "${SUBSET[@]}"
submit v12_selfgc_atm 16:00:00 $B/atm_selfgc.yaml "${SUBSET[@]}"
