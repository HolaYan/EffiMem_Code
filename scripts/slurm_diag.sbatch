#!/bin/bash
#SBATCH --job-name=vagent-diag
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm_diag_%j.log
# Several runs back-to-back on ONE vLLM server (saves the server start-up per run).
#
#   sbatch scripts/slurm_diag.sbatch <run_yaml> [<run_yaml> ...] [--set k=v ...]
#   sbatch scripts/slurm_diag.sbatch configs/runs/androtmem_agent_dev.yaml \
#          configs/runs/v8/<run>.yaml \
#          --set subset.shuffle=true --set subset.limit=200
#
# Always sample with subset.shuffle=true: the first N items of a dataset are a few tasks/documents
# (AndroTMem's first 50 = 18 base tasks, MMLB's = ~6 documents). Same seed => same sample in every run.
#
# DIAG_SERVE=<serve_yaml> overrides the serve config of the first run yaml (e.g. the 1-replica
# configs/serve/qwen3vl8b_dev1.yaml for a 1-GPU job). Ask --gres to match its replica count.
#
# All runs must use the same serve yaml (taken from the first run yaml). --set flags apply to every
# run. A failing run is logged and the next one still starts. Afterwards image redundancy is
# computed for every finished run dir (images are only readable here, on the cluster).
#
# Prefix cache: before every run except the first, the cache is emptied so a run cannot reuse
# prefixes cached by the previous one (that would make computed tokens order-dependent).
# DIAG_CACHE_RESET=reset (default: POST /reset_prefix_cache, restart if refused) | restart | none.
# What happened is logged as "# cache: <mode> before <yaml>" in logs/diag_<job>.runs.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
RUN_YAMLS=()
while [ $# -gt 0 ] && [[ "$1" != --* ]]; do RUN_YAMLS+=("$1"); shift; done
[ ${#RUN_YAMLS[@]} -gt 0 ] || { echo "usage: sbatch scripts/slurm_diag.sbatch <run_yaml>... [--set k=v ...]"; exit 2; }
RUN_YAML="${RUN_YAMLS[0]}"
SERVE_YAML="${DIAG_SERVE:-}"

SCRATCH_DIR="${VAGENT_SCRATCH:-$PWD}"  # your own scratch: export VAGENT_SCRATCH=/scratch/<netid>
export HF_HOME=$SCRATCH_DIR/.huggingface
# $HOME is over quota on this cluster: send every cache to /scratch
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
# enables vLLM's /reset_prefix_cache endpoint (dev endpoints are off by default)
export VLLM_SERVER_DEV_MODE=1
export PATH="$PWD/.venv-vllm/bin:$PATH"
nvidia-smi -L

if [ -z "$SERVE_YAML" ]; then
  SERVE_YAML=$(.venv/bin/python - "$RUN_YAML" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["serve"])
PY
)
fi
echo "runs=${RUN_YAMLS[*]} serve=$SERVE_YAML extra: $*"

SERVE_YAML=$(.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --job-copy)  # ports unique to this job (several jobs can share a node)
.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --launch

PORTS=$(.venv/bin/python - "$SERVE_YAML" <<'PY'
import sys, yaml
print(" ".join(str(r["port"]) for r in yaml.safe_load(open(sys.argv[1]))["replicas"]))
PY
)
source scripts/serve_lib.sh
wait_healthy

# GPU utilization trace (check it after the run: util should sit near 100% while episodes are in flight)
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 30 \
  > "logs/gpuutil_${SLURM_JOB_ID}.csv" &
GPUMON=$!
trap 'kill $GPUMON 2>/dev/null || true' EXIT

RUNS_LOG="logs/diag_${SLURM_JOB_ID:-local}.runs"
FAILED=()
FIRST=1
for y in "${RUN_YAMLS[@]}"; do
  if [ "$FIRST" = 1 ]; then
    how="fresh-server"; FIRST=0
  else
    how=$(reset_prefix_cache "${DIAG_CACHE_RESET:-reset}") || { echo "!!! cache reset failed before $y, stopping"; FAILED+=("$y"); break; }
  fi
  echo "# cache: $how before $y" | tee -a "$RUNS_LOG"
  echo "=== $(date -Is) run $y"
  # serve last: a --set serve=... among the extra args must not point the runner away from THIS job's server
  if ! .venv/bin/python -m vagent.runner run --config "$y" "$@" --set "serve=$SERVE_YAML" | tee -a "$RUNS_LOG"; then
    echo "!!! run failed: $y"; FAILED+=("$y")
  fi
done

# image redundancy + refreshed summary.json for every run dir this job produced
RUN_DIRS=$(grep -E '^/|^runs/' "$RUNS_LOG" | sort -u || true)
if [ -n "$RUN_DIRS" ]; then
  .venv/bin/python -m vagent.profiling.image_redundancy $RUN_DIRS || echo "!!! image_redundancy failed"
  .venv/bin/python -m vagent.profiling.run_summary $RUN_DIRS --table "logs/diag_${SLURM_JOB_ID:-local}_summary.csv" || true
fi
[ ${#FAILED[@]} -eq 0 ] || { echo "failed runs: ${FAILED[*]}"; exit 1; }
