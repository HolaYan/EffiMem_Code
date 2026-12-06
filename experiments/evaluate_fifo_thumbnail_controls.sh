#!/bin/bash
# v10 (2026-10-28): matched-budget FIFO / thumbnail comparators and the Full+T reference, Qwen3-VL-8B condition A,
# one job (one server): LongDocURL, MMLB, XL-DocBench, AndroTMem x {fifo_b8k, thumb_recent_b8k, thumb_value_b8k, fullT}.
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
SERVE1=configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml
C=configs/runs/v10/comparators
Y=()
for ds in longdocurl mmlb xldocbench atm; do for t in fifo_b8k thumb_recent_b8k thumb_value_b8k fullT; do Y+=("$C/${ds}_A_$t.yaml"); done; done
submit v10_comparators 22:00:00 "${Y[@]}" "${SUBSET[@]}"
