#!/bin/bash
#SBATCH --job-name=vagent-labels
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm_labels_%j.log
# v8 (2026-10-26): signed-loss label generation on one vLLM server (scripts/slurm_diag.sbatch's server part).
#   LABEL_RUNS="<run glob>=<out dir> [<run glob>=<out dir> ...]" \
#   sbatch scripts/slurm_labels.sbatch <serve_yaml> <generate.py args...>
#   e.g. LABEL_RUNS='runs/v8_androtmem_full_pred_train_*=runs/v8_labels_atm_s0' \
#        sbatch scripts/slurm_labels.sbatch configs/serve/qwen3vl8b_dev1_v2.yaml --calls-every 5 --max-slots 12 --shard 0/4
# The runs are processed back to back on the same server (a failing one does not stop the next).
# v11 (2026-10-29): VLLM_BATCH_INVARIANT=1 after all - a label is the difference of two forwards of ~10K tokens, and the
# batching noise of the default kernels is of the same order as most labels (median |d| 0.006 nats/token on the v8 docs
# labels); batch-invariant kernels make the difference the model's own. The reference forward is repeated once (ref2)
# so the remaining floor is measured.
export VLLM_BATCH_INVARIANT=1
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
SERVE_YAML="$1"; shift
SCRATCH_DIR="${VAGENT_SCRATCH:-$PWD}"
export HF_HOME=$SCRATCH_DIR/.huggingface
export XDG_CACHE_HOME=$SCRATCH_DIR/.cache
export VLLM_CACHE_ROOT=$SCRATCH_DIR/.cache/vllm
export FLASHINFER_WORKSPACE_BASE=$SCRATCH_DIR
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH_DIR/.cache/torchinductor
export TRITON_CACHE_DIR=$SCRATCH_DIR/.cache/triton
export VLLM_NO_USAGE_STATS=1
# v12: image_embeds parts as node-local files instead of base64 (vagent/trace/transport.py; server patched by
# scripts/patch_vllm_embeds_file.py). $TMPDIR = /state/partition1/job-<id>, removed with the job.
export VAGENT_EMBEDS_DIR="${TMPDIR:-/tmp}/vagent_embeds_${SLURM_JOB_ID:-$$}"
mkdir -p "$VAGENT_EMBEDS_DIR"
export VLLM_SERVER_DEV_MODE=1     # /reset_prefix_cache (used when reply tokens were served from the cache)
export PATH="$PWD/.venv-vllm/bin:$PATH"
nvidia-smi -L
echo "serve=$SERVE_YAML args: $*"
SERVE_YAML=$(.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --job-copy)
.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --launch
PORTS=$(.venv/bin/python - "$SERVE_YAML" <<'PY'
import sys, yaml
print(" ".join(str(r["port"]) for r in yaml.safe_load(open(sys.argv[1]))["replicas"]))
PY
)
source scripts/serve_lib.sh
wait_healthy
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 30 \
  > "logs/gpuutil_${SLURM_JOB_ID}.csv" &
GPUMON=$!
trap 'kill $GPUMON 2>/dev/null || true' EXIT
: "${LABEL_RUNS:?set LABEL_RUNS='<run glob>=<out dir> ...'}"
FAILED=()
for pair in $LABEL_RUNS; do
  run_glob="${pair%%=*}"; out_dir="${pair#*=}"
  echo "=== $(date -Is) labels: run=$run_glob out=$out_dir"
  if ! .venv/bin/python -m vagent.labels.generate --run "$run_glob" --out "$out_dir" "$@" --serve "$SERVE_YAML"; then
    echo "!!! labels failed: $run_glob"; FAILED+=("$run_glob")
  fi
done
[ ${#FAILED[@]} -eq 0 ] || { echo "failed: ${FAILED[*]}"; exit 1; }
