#!/bin/bash
# v12 (2026-10-31): TRACE reproduced from its paper (policy hist_trace; configs/runs/v12/trace), Qwen3-VL-8B, the same
# embeds serve, dev subset and account as the v11 comparator jobs (experiments/evaluate_adapted_baseline_controls.sh).
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
SERVE1=configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml
T=configs/runs/v12/trace
SB_OVERRIDES=(--account="${SB_ACCOUNT:?export SB_ACCOUNT=<slurm account>}")
submit v12_trace_docs 16:00:00 $T/longdocurl_trace.yaml $T/mmlb_trace.yaml $T/xldocbench_trace.yaml "${SUBSET[@]}"
submit v12_trace_atm 16:00:00 $T/atm_trace.yaml "${SUBSET[@]}"
