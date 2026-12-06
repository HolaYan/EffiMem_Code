#!/bin/bash
# v11 baselines (2026-10-29): the same-interface adaptations of the comparators on Qwen3-VL-8B (dev 200, 8K), two jobs,
# one vLLM server each (configs from experiments/generate_controller_configs.py -> configs/runs/v11/baselines):
#   v11_baselines_docs   9 runs: {CADOC-adapt, TRACE-adapt, Self-GC-adapt} x {LongDocURL, MMLB, XL-DocBench}
#   v11_baselines_atm    5 runs: the three on AndroTMem + ASM (official protocol v3) + official v1 full history
# Usage: bash experiments/evaluate_adapted_baseline_controls.sh
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
SERVE1=configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml
L=configs/runs/v11
SB_OVERRIDES=(--account="${SB_ACCOUNT:?export SB_ACCOUNT=<slurm account>}")
submit v11_baselines_docs 14:00:00 $(cat $L/baselines_docs.list) "${SUBSET[@]}"
submit v11_baselines_atm 12:00:00 $(cat $L/baselines_atm.list) "${SUBSET[@]}"
