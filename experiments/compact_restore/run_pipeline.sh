#!/bin/bash
# v13: Sec. 4.5 reproduction, step by step (docs/compact-visual-memory-running-guide.md).
# Run one STAGE at a time and look at the outputs before the next one; every submission is logged to
# experiments/submitted.tsv like experiments/common.sh does.
#   STAGE=prep   bash experiments/compact_restore/run_pipeline.sh      # deck indices + LongDocURL-FT (CPU)
#   STAGE=ocr    bash experiments/compact_restore/run_pipeline.sh      # page dumps + RapidOCR (CPU, .venv-ocr)
#   STAGE=e0     bash experiments/compact_restore/run_pipeline.sh      # E0.1: full / k16 on val (compare with the original val numbers)
#   STAGE=train  bash experiments/compact_restore/run_pipeline.sh      # E1: k16R + ablations (791 steps each), selector features
#   STAGE=sel    bash experiments/compact_restore/run_pipeline.sh      # learned-1 probe + choices, ColQwen2 choices (val, test, LDU)
#   STAGE=parity bash experiments/compact_restore/run_pipeline.sh      # E0.2: HF vs vLLM on val
#   STAGE=test   bash experiments/compact_restore/run_pipeline.sh      # E2 + E3: the ONE confirmation run (test + LDU-FT), frozen config
# DRY_RUN=1 prints the sbatch lines only.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
mkdir -p logs
: "${STAGE:?set STAGE=prep|ocr|e0|train|sel|parity|test}"
: "${DRY_RUN:=0}"
: "${SVQA:=data/SlideVQA/hf}"                 # HF parquet shards under $SVQA/data
: "${LDU:=data/LongDocURL}"
: "${D:=data/k16r}"
: "${OCRD:=data/ocr_cache}"
: "${R:=runs/v13}"
: "${TMP:=${VAGENT_SCRATCH:-$PWD}/tmp}"
: "${SERVE:=configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml}"
: "${TRAIN_SB:=}"                            # e.g. "--partition=<partition> --gres=gpu:h100:1 --account=<account>"
JOBS_LOG=experiments/submitted.tsv

sub() {   # sub <tag> <sbatch args...>
  local tag=$1; shift
  echo "+ sbatch --parsable --job-name=va-v13-$tag $*" >&2
  [ "$DRY_RUN" = 1 ] && { echo 0; return 0; }
  local jid
  jid=$(sbatch --parsable --job-name="va-v13-$tag" "$@")
  jid=${jid%%;*}
  printf '%s\t%s\t%s\n' "$(date -Is)" "$jid" "v13_$tag" >> "$JOBS_LOG"
  echo "  -> $jid" >&2
  echo "$jid"
}
PY=.venv/bin/python
OCR_TR=$OCRD/k16r_slidevqa_train_rapidocr.json
OCR_VA=$OCRD/k16r_slidevqa_val_rapidocr.json
OCR_TE=$OCRD/k16r_slidevqa_test_rapidocr.json
OCR_LDU=$OCRD/k16r_ldu_ft_rapidocr.json
TRAIN_IX=$D/slidevqa_train_index.json; VAL_IX=$D/slidevqa_val_index.json; TEST_IX=$D/slidevqa_test_index.json
LDU_IX=$D/ldu_ft_index.json
RES="k16r=$R/k16r/k16r.pt k16r-kl=$R/k16r-kl/k16r.pt k16r-o=$R/k16r-o/k16r.pt full-r=$R/full-r/k16r.pt"
SVQA_CONDS=full,k16,k16r,bm25-1,colqwen-1,learned-1,learned-1+k16r,colqwen-1+k16r,k16r-kl,learned-1+k16r-kl,learned-1+k16r-o,full-r
LDU_CONDS=full,k16,k16r,bm25-1,learned-1,colqwen-1,oracle-1,learned-1+k16r,colqwen-1+k16r,k16r-o
EFF_CONDS=full,k16,k16r,colqwen-1,colqwen-1+k16r,learned-1+k16r

case "$STAGE" in
prep)
  sub prep-svqa experiments/compact_restore/cpu.sbatch $PY experiments/compact_restore/prep_slidevqa.py --root "$SVQA" --out-dir "$D"
  sub prep-ldu experiments/compact_restore/cpu.sbatch $PY experiments/compact_restore/prep_ldu.py --root "$LDU" --out-dir "$D" ;;
ocr)
  for s in train val test; do
    j=$(sub dump-$s experiments/compact_restore/cpu.sbatch $PY experiments/compact_restore/dump_pages.py --index "$D/slidevqa_${s}_index.json" \
        --root "$SVQA" --out "$TMP/k16r_${s}_pages.pkl")
    sub ocr-$s --dependency=afterok:$j --cpus-per-task=16 --time=12:00:00 experiments/compact_restore/cpu.sbatch \
        .venv-ocr/bin/python experiments/svqa_ocr.py --pages-pkl "$TMP/k16r_${s}_pages.pkl" --workers 8 --threads 2 \
        --out "$OCRD/k16r_slidevqa_${s}_rapidocr.json"
  done
  j=$(sub dump-ldu experiments/compact_restore/cpu.sbatch $PY experiments/compact_restore/dump_pages.py --index "$LDU_IX" --root "$D" \
      --out "$TMP/k16r_ldu_pages.pkl")
  sub ocr-ldu --dependency=afterok:$j --cpus-per-task=16 --time=12:00:00 experiments/compact_restore/cpu.sbatch \
      .venv-ocr/bin/python experiments/svqa_ocr.py --pages-pkl "$TMP/k16r_ldu_pages.pkl" --workers 8 --threads 2 \
      --out "$OCR_LDU" ;;
e0)
  sub e0-val experiments/compact_restore/gpu.sbatch experiments/compact_restore/evaluate.py --index "$VAL_IX" --root "$SVQA" --ocr "$OCR_VA" \
      --conditions full,k16 --out "$R/eval/svqa_val_e0" ;;
train)
  for spec in "k16r:" "k16r-kl:--ce-weight 0" "k16r-o:--teacher oracle --ce-weight 0" "full-r:--mode full-r"; do
    name=${spec%%:*}; extra=${spec#*:}
    # shellcheck disable=SC2086
    sub train-$name $TRAIN_SB experiments/compact_restore/gpu.sbatch experiments/compact_restore/train_k16r.py --name "$name" \
        --index "$TRAIN_IX" --root "$SVQA" --ocr "$OCR_TR" --out "$R/$name" $extra
  done
  sub selfeat-train experiments/compact_restore/gpu.sbatch experiments/compact_restore/selector_features.py --part train+dev --index "$TRAIN_IX" \
      --root "$SVQA" --ocr "$OCR_TR" --out "$R/selector_feats"
  for s in val test; do
    sub selfeat-$s experiments/compact_restore/gpu.sbatch experiments/compact_restore/selector_features.py --part $s \
        --index "$D/slidevqa_${s}_index.json" --root "$SVQA" --ocr "$OCRD/k16r_slidevqa_${s}_rapidocr.json" \
        --out "$R/selector_feats"
  done
  sub selfeat-ldu experiments/compact_restore/gpu.sbatch experiments/compact_restore/selector_features.py --part ldu --index "$LDU_IX" \
      --root "$D" --ocr "$OCR_LDU" --out "$R/selector_feats" ;;
sel)
  sub probe experiments/compact_restore/gpu.sbatch experiments/compact_restore/train_selector.py --feats "$R/selector_feats" \
      --out "$R/learned1" --device cuda
  for s in val test ldu; do
    ix=$D/slidevqa_${s}_index.json; root=$SVQA; [ $s = ldu ] && { ix=$LDU_IX; root=$D; }
    sub colqwen-$s experiments/compact_restore/gpu.sbatch experiments/compact_restore/colqwen_select.py --index "$ix" --root "$root" \
        --out "$R/choices/colqwen_$s.json"
  done
  echo "after the probe job: $PY experiments/compact_restore/train_selector.py --choose $R/learned1/probe.pt" \
       "--feats-file $R/selector_feats/<split>.pt --choices-out $R/choices/learned_<split>.json  (val, test, ldu)" ;;
parity)
  sub parity-hf experiments/compact_restore/gpu.sbatch experiments/compact_restore/evaluate.py --index "$VAL_IX" --root "$SVQA" --ocr "$OCR_VA" \
      --conditions "$EFF_CONDS" --residual $RES --choices learned=$R/choices/learned_val.json \
      colqwen=$R/choices/colqwen_val.json --out "$R/eval/svqa_val"
  sub parity-vllm experiments/compact_restore/vllm_measure.sbatch "$SERVE" --index "$VAL_IX" --root "$SVQA" --ocr "$OCR_VA" \
      --conditions "$EFF_CONDS" --residual $RES --choices learned=$R/choices/learned_val.json \
      colqwen=$R/choices/colqwen_val.json --out "$R/vllm/svqa_val"
  echo "then: $PY experiments/compact_restore/compare_preds.py --hf $R/eval/svqa_val/rows.jsonl --vllm $R/vllm/svqa_val/rows.jsonl" ;;
test)
  echo "ONE confirmation run on test: commit the frozen configuration (checkpoint sha256s, choices files) first."
  sub test-svqa experiments/compact_restore/gpu.sbatch experiments/compact_restore/evaluate.py --index "$TEST_IX" --root "$SVQA" --ocr "$OCR_TE" \
      --conditions "$SVQA_CONDS" --residual $RES --choices learned=$R/choices/learned_test.json \
      colqwen=$R/choices/colqwen_test.json --out "$R/eval/svqa_test"
  sub test-ldu experiments/compact_restore/gpu.sbatch experiments/compact_restore/evaluate.py --data ldu --index "$LDU_IX" --root "$D" \
      --ocr "$OCR_LDU" --conditions "$LDU_CONDS" --residual $RES --choices learned=$R/choices/learned_ldu.json \
      colqwen=$R/choices/colqwen_ldu.json --out "$R/eval/ldu_test"
  sub test-vllm-svqa experiments/compact_restore/vllm_measure.sbatch "$SERVE" --index "$TEST_IX" --root "$SVQA" --ocr "$OCR_TE" \
      --conditions "$EFF_CONDS" --residual $RES --choices learned=$R/choices/learned_test.json \
      colqwen=$R/choices/colqwen_test.json --out "$R/vllm/svqa_test"
  sub test-vllm-ldu experiments/compact_restore/vllm_measure.sbatch "$SERVE" --data ldu --index "$LDU_IX" --root "$D" \
      --ocr "$OCR_LDU" --conditions "$EFF_CONDS" --residual $RES --choices learned=$R/choices/learned_ldu.json \
      colqwen=$R/choices/colqwen_ldu.json --out "$R/vllm/ldu_test"
  echo "then: $PY experiments/compact_restore/analyze.py --svqa $R/eval/svqa_test/rows.jsonl --ldu $R/eval/ldu_test/rows.jsonl" \
       "--vllm-svqa $R/vllm/svqa_test/summary.json --vllm-ldu $R/vllm/ldu_test/summary.json --out runs/v13/analysis" ;;
*) echo "unknown STAGE=$STAGE"; exit 2 ;;
esac
