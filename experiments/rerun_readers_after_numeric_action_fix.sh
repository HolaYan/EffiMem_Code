#!/bin/bash
# v13 (2026-11-11): AndroTMem rerun of the two text-tool-mode readers whose GUI rows were near zero. In text tool mode
# <parameter=x>938</parameter> reached the env as the string "938" and the number-typed act schema rejected it:
# 6,664 of 6,713 rejections in the Gemma-3 full run, about half of InternVL3.5's. Env.execute now converts bare decimal
# strings (vagent/envs/base.py coerce_numeric_strings); box strings and quoted 0-1 values are still rejected.
# Same configs, serve, and 200-item subset as v10; one job per reader, Full and the 8K text ladder back to back.
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
R=configs/runs/v10/readers
for k in gemma3 internvl35; do
  hours=16
  [ "$k" != internvl35 ] || hours=20
  SERVE1=configs/serve/v10_$k.yaml
  SB_OVERRIDES=(--account="${SB_ACCOUNT:?export SB_ACCOUNT=<slurm account>}" --gres=gpu:l40s:1)
  submit v13_coerce_$k "$hours:00:00" $R/${k}_atm_full.yaml $R/${k}_atm_b8k.yaml "${SUBSET[@]}"
done
