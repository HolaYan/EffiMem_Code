#!/bin/bash
# v9 (2026-10-28): pooled arms again after the egress fix (commit after 21e2c57). The first pooled runs (21106668,
# 21106669, the pool_kc arms of 21133057/59/60) died per request with vLLM's "Mixing raw image and embedding inputs is
# not allowed": once a pooled item is in a request every image goes as features now (hist_pool.transform_request).
#   AndroTMem A pooled 8K (8 h); documents: one job with the three pool_kc arms back to back (6 h). The round-2 B/C
#   pooled arms (21106677 / 21106681) are still queued and pick the fixed code up when they start.
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
C=(--set "concurrency_per_replica=$CONC")
SERVE1=configs/serve/qwen3vl8b_dev1_v9atmA_embeds.yaml
submit v9_atm_A_pool_b8k 8:00:00 configs/runs/v9/atm_A_pool_b8k.yaml "${SUBSET[@]}" "${C[@]}"
SERVE1=configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml
submit v9_docs_A_pool_kc 6:00:00 configs/runs/v9/mmlb_A_pool_kc.yaml configs/runs/v9/longdocurl_A_pool_kc.yaml configs/runs/v9/xldocbench_A_pool_kc.yaml "${SUBSET[@]}" "${C[@]}"
