#!/bin/bash
#SBATCH --job-name=vagent-run
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm_run_%j.log
# Serve vLLM (one replica per GPU) and run the harness in one job.
#
#   sbatch scripts/slurm_run.sbatch <run_yaml> [serve_yaml] [--set k=v ...]
#   sbatch scripts/slurm_run.sbatch configs/runs/mmlb_doc_dev.yaml \
#          configs/serve/qwen3vl8b_dev1.yaml --set subset.limit=50
#
# serve_yaml overrides the one referenced by the run yaml (both the launched servers and,
# via --set serve=..., what the runner connects to). Ask --gres to match its replica count.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
RUN_YAML="$1"; shift
SERVE_YAML=""
if [ $# -gt 0 ] && [[ "$1" != --* ]]; then SERVE_YAML="$1"; shift; fi

SCRATCH_DIR="${VAGENT_SCRATCH:-$PWD}"  # your own scratch: export VAGENT_SCRATCH=<large disk>
export HF_HOME=$SCRATCH_DIR/.huggingface
# $HOME is over quota on this cluster: send every cache to /scratch
export XDG_CACHE_HOME=$SCRATCH_DIR/.cache
export VLLM_CACHE_ROOT=$SCRATCH_DIR/.cache/vllm
export FLASHINFER_WORKSPACE_BASE=$SCRATCH_DIR
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH_DIR/.cache/torchinductor
export TRITON_CACHE_DIR=$SCRATCH_DIR/.cache/triton
export VLLM_NO_USAGE_STATS=1
export PATH="$PWD/.venv-vllm/bin:$PATH"
nvidia-smi -L

if [ -z "$SERVE_YAML" ]; then
  SERVE_YAML=$(.venv/bin/python - "$RUN_YAML" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["serve"])
PY
)
fi
echo "run=$RUN_YAML serve=$SERVE_YAML extra: $*"

SERVE_YAML=$(.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --job-copy)  # ports unique to this job (several jobs can share a node)
.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --launch

PORTS=$(.venv/bin/python - "$SERVE_YAML" <<'PY'
import sys, yaml
print(" ".join(str(r["port"]) for r in yaml.safe_load(open(sys.argv[1]))["replicas"]))
PY
)
for p in $PORTS; do
  for i in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$p/health" >/dev/null && break
    if [ "$i" = 120 ]; then echo "replica :$p never became healthy"; tail -30 "logs/vllm_$p.log"; exit 1; fi
    sleep 10
  done
  echo "replica :$p healthy"
done

# GPU utilization trace (check it after the run: util should sit near 100% while episodes are in flight)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 30 \
  > "logs/gpuutil_${SLURM_JOB_ID}.csv" &
GPUMON=$!
trap 'kill $GPUMON 2>/dev/null || true' EXIT

.venv/bin/python -m vagent.runner run --config "$RUN_YAML" "$@" --set "serve=$SERVE_YAML"  # serve last: this job's server
