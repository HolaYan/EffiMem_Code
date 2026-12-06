#!/bin/bash
#SBATCH --job-name=vagent-healthcheck
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm_healthcheck_%j.log
# Serve the dev model (one vLLM replica per GPU) and run the docs/agent-runtime-architecture.md §3 healthcheck.
# Submit from the repo root:  sbatch scripts/slurm_healthcheck.sbatch [serve_yaml]
# Passes iff the log ends with  "pass": true

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
SERVE_YAML="${1:-configs/serve/qwen3vl8b_dev.yaml}"

SCRATCH_DIR="${VAGENT_SCRATCH:-$PWD}"  # where caches go: export VAGENT_SCRATCH=<large disk>
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/.huggingface}
export XDG_CACHE_HOME=$SCRATCH_DIR/.cache
export VLLM_CACHE_ROOT=$SCRATCH_DIR/.cache/vllm
export FLASHINFER_WORKSPACE_BASE=$SCRATCH_DIR            # -> $BASE/.cache/flashinfer
export TORCHINDUCTOR_CACHE_DIR=$SCRATCH_DIR/.cache/torchinductor
export TRITON_CACHE_DIR=$SCRATCH_DIR/.cache/triton
export VLLM_NO_USAGE_STATS=1                                 # usage reporter also writes ~/.config
export PATH="$PWD/.venv-vllm/bin:$PATH"          # vllm binary for serve_replicas.py
nvidia-smi -L

# one vLLM server per GPU (ports from the serve yaml), logs to logs/vllm_<port>.log
SERVE_YAML=$(.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --job-copy)  # ports unique to this job (several jobs can share a node)
.venv/bin/python scripts/serve_replicas.py "$SERVE_YAML" --launch

# wait until every replica answers /health (weights load takes a few minutes)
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

.venv/bin/python scripts/healthcheck.py --serve "$SERVE_YAML"
