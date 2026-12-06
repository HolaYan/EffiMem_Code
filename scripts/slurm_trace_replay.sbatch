#!/bin/bash
#SBATCH --job-name=vagent-trace-replay
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm_trace_replay_%j.log
# E3 redesign: replay recorded request traces at several concurrency levels on ONE dedicated server,
# emptying the prefix cache before every replay. Writes <run>/trace_replay_c<N>.json per run x level.
#   sbatch scripts/slurm_trace_replay.sbatch "<run> <run> ..." "1 4 8 16" [serve_yaml] [limit_episodes]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
RUNS="$1"; LEVELS="${2:-1 4 8 16}"; SERVE_YAML="${3:-configs/serve/qwen3vl8b_dev1.yaml}"; LIMIT="${4:-}"
SCRATCH_DIR="${VAGENT_SCRATCH:-$PWD}"
export HF_HOME=$SCRATCH_DIR/.huggingface XDG_CACHE_HOME=$SCRATCH_DIR/.cache VLLM_CACHE_ROOT=$SCRATCH_DIR/.cache/vllm
export FLASHINFER_WORKSPACE_BASE=$SCRATCH_DIR TORCHINDUCTOR_CACHE_DIR=$SCRATCH_DIR/.cache/torchinductor
export TRITON_CACHE_DIR=$SCRATCH_DIR/.cache/triton VLLM_NO_USAGE_STATS=1 VLLM_SERVER_DEV_MODE=1
export PATH="$PWD/.venv-vllm/bin:$PATH"
nvidia-smi -L
SERVE_YAML=$(.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --job-copy)  # ports unique to this job (several jobs can share a node)
.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --launch
PORTS=$(.venv/bin/python -c "import sys,yaml;print(' '.join(str(r['port']) for r in yaml.safe_load(open(sys.argv[1]))['replicas']))" "$SERVE_YAML")
source scripts/serve_lib.sh
wait_healthy
PORT=${PORTS%% *}
for run in $RUNS; do
  for c in $LEVELS; do
    curl -sf -X POST "http://127.0.0.1:$PORT/reset_prefix_cache" >/dev/null || echo "!!! reset_prefix_cache refused"
    echo "=== $(date -Is) replay $run at concurrency $c"
    .venv/bin/python scripts/replay_trace.py --run "$run" --url "http://127.0.0.1:$PORT" --concurrency "$c" \
      ${LIMIT:+--limit-episodes $LIMIT} --out "$run/trace_replay_c$c.json" || echo "!!! replay failed: $run c=$c"
  done
done
