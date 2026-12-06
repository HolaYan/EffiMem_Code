#!/bin/bash
#SBATCH --job-name=va-v13-vllm
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/v13_vllm_%j.log
# v13 E3: one vLLM server with the main paper's Qwen3-VL-8B serve config (+ mm embeds), then measure_vllm.py on the
# same GPU (the client holds the vision tower, the residual module; ColQwen2 choices/costs come from its own job).
#   sbatch experiments/compact_restore/vllm_measure.sbatch configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml <measure_vllm.py args>
# The --url is filled in from the job's own port. VLLM_SERVER_DEV_MODE=1 enables /reset_prefix_cache between
# conditions. Same environment as scripts/slurm_labels.sbatch (batch-invariant kernels off here: we measure cost,
# not label differences; set VLLM_BATCH_INVARIANT=1 for the E0.2 parity run if the main runs used it).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
SERVE_YAML="$1"; shift
SCRATCH_DIR="${VAGENT_SCRATCH:-$PWD}"
export HF_HOME=$SCRATCH_DIR/.huggingface HF_HUB_OFFLINE=1 XDG_CACHE_HOME=$SCRATCH_DIR/.cache
export VLLM_CACHE_ROOT=$SCRATCH_DIR/.cache/vllm FLASHINFER_WORKSPACE_BASE=$SCRATCH_DIR
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH_DIR/.cache/torchinductor TRITON_CACHE_DIR=$SCRATCH_DIR/.cache/triton
export VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1
export PATH="$PWD/.venv-vllm/bin:$PATH"
nvidia-smi -L
SERVE_YAML=$(.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --job-copy)
.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --launch
PORTS=$(.venv/bin/python - "$SERVE_YAML" <<'PY'
import sys, yaml
print(" ".join(str(r["port"]) for r in yaml.safe_load(open(sys.argv[1]))["replicas"]))
PY
)
source scripts/serve_lib.sh
wait_healthy
PORT=${PORTS%% *}
SERVED=$(.venv/bin/python -c "import sys,yaml; print(yaml.safe_load(open('$SERVE_YAML')).get('served_model_name','qwen3-vl-8b'))")
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 5 > "logs/gpuutil_${SLURM_JOB_ID}.csv" &
GPUMON=$!
trap 'kill $GPUMON 2>/dev/null || true; pkill -u "$(id -u)" -f -- "vllm serve .*--port $PORT( |\$)" || true' EXIT
echo "+ measure_vllm --url http://127.0.0.1:$PORT --served-model $SERVED $*"
.venv/bin/python experiments/compact_restore/measure_vllm.py --url "http://127.0.0.1:$PORT" --served-model "$SERVED" "$@"
