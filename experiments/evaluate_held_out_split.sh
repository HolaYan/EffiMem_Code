#!/bin/bash
# Test split (2026-10-26): confirmation runs of the frozen main settings on the fixed test split of every dataset
# (configs/splits/*.json, part=test, set inside each configs/runs/test yaml; no cluster shared with the 200-item
# dev set). Sizes: AndroTMem 172 tasks (60 base tasks), MMLB 196 questions (28 documents), LongDocURL 1,082
# (249 documents), XL-DocBench 388. Arms: full history (reference) and the method (GUI: 8K + UI text +
# min_text_chars 120, plus the 8K ablation; docs: 8K + page text in the budget). Dev-set wall times: AndroTMem
# full 200 tasks 8.6 h, method 1.2 h per arm; the three doc sets (600 items) full 1.2 h, method 0.9 h.
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
SERVE1=configs/serve/qwen3vl8b_dev1_v2.yaml
C=(--set "concurrency_per_replica=$CONC")
T=configs/runs/test
submit test_atm_full ${TIME_ATM_FULL:-12:00:00} $T/androtmem_full.yaml "${C[@]}"
submit test_atm_method ${TIME_ATM_METHOD:-6:00:00} $T/androtmem_method_b8k_short.yaml $T/androtmem_method_b8k.yaml "${C[@]}"
submit test_docs_full ${TIME_DOCS:-12:00:00} $T/mmlb_full.yaml $T/longdocurl_full.yaml $T/xldocbench_full.yaml "${C[@]}"
submit test_docs_method ${TIME_DOCS:-12:00:00} $T/mmlb_method.yaml $T/longdocurl_method.yaml $T/xldocbench_method.yaml "${C[@]}"
