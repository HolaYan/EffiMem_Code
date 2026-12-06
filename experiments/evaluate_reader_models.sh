#!/bin/bash
# Cross-reader full-history and 8K text-memory comparisons, one vLLM server per reader.
# Qwen32B, InternVL3.5, and Gemma3 cover three document benchmarks plus AndroTMem.
# GLM covers document benchmarks only, matching the paper's reported reader panel.
# Usage: bash experiments/evaluate_reader_models.sh <reader> [<reader> ...]
# Readers: internvl35 glm46v qwen32b gemma3 (qwen32b uses two L40S GPUs).
source "$(dirname "$0")/common.sh"
export VLLM_BATCH_INVARIANT=1
R=configs/runs/v10/readers
[ $# -gt 0 ] || { echo "usage: bash experiments/evaluate_reader_models.sh <internvl35|glm46v|qwen32b|gemma3> ..." >&2; exit 2; }
# Validate the whole selection before submitting any job. Use case for macOS Bash 3 compatibility.
for k in "$@"; do
  case "$k" in internvl35|glm46v|qwen32b|gemma3) ;; *) echo "not a paper reader: $k" >&2; exit 2 ;; esac
done
for k in "$@"; do
  hours=22; gres=gpu:l40s:1
  [ "$k" != qwen32b ] || { hours=36; gres=gpu:l40s:2; }
  SERVE1=configs/serve/v10_$k.yaml
  SB_OVERRIDES=(--account="${SB_ACCOUNT:?export SB_ACCOUNT=<slurm account>}" --gres="$gres")
  yamls=("$R/${k}_longdocurl_kc.yaml" "$R/${k}_longdocurl_full.yaml" "$R/${k}_mmlb_kc.yaml" "$R/${k}_mmlb_full.yaml"
    "$R/${k}_xldocbench_kc.yaml" "$R/${k}_xldocbench_full.yaml")
  # The final paper reports GLM only on documents, with thinking disabled by v10_glm46v.yaml.
  [ "$k" = glm46v ] || yamls+=("$R/${k}_atm_b8k.yaml" "$R/${k}_atm_full.yaml")
  submit v10_$k "$hours:00:00" "${yamls[@]}" "${SUBSET[@]}"
done
