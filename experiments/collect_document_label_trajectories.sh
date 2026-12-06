#!/bin/bash
# v8 (2026-10-26): full-history reference runs on the document pred_train splits (MMLB 68, LongDocURL 331, XL 126
# items) for signed-loss label generation and cost-model fitting. One job, three runs back to back.
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
SERVE1=configs/serve/qwen3vl8b_dev1_v2.yaml
submit v8_docs_full_pred_train ${TIME:-6:00:00} configs/runs/v8/labels/{mmlb,longdocurl,xldocbench}_full_pred_train.yaml \
  --set "concurrency_per_replica=$CONC"
