#!/bin/bash
# v10 (2026-10-28): budget sensitivity B = 4K / 16K on Qwen3-VL-8B (condition A), one job: ATM + three document sets,
# all under the v9 A serve (0.84 GPU memory, mm-embeds on), VLLM_BATCH_INVARIANT=1 as in v9.
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
SERVE1=configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml
submit v10_budget_sweep 10:00:00 \
  configs/runs/v10/longdocurl_A_method_kc_b4k.yaml configs/runs/v10/longdocurl_A_method_kc_b16k.yaml \
  configs/runs/v10/atm_A_method_b4k.yaml configs/runs/v10/atm_A_method_b16k.yaml \
  configs/runs/v10/mmlb_A_method_kc_b4k.yaml configs/runs/v10/mmlb_A_method_kc_b16k.yaml \
  configs/runs/v10/xldocbench_A_method_kc_b4k.yaml configs/runs/v10/xldocbench_A_method_kc_b16k.yaml \
  "${SUBSET[@]}"
