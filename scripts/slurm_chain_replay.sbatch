#!/bin/bash
#SBATCH --job-name=vagent-chain-replay
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm_diag_%j.log
# Prefix-replay probe whose SOURCE run is produced by another job. Submit with a dependency:
#   sbatch --dependency=afterok:<source_job> scripts/slurm_chain_replay.sbatch <source_job> <run_yaml>... [--set k=v ...]
# The source is the FIRST run dir listed in logs/diag_<source_job>.runs (e.g. NoOp #1 of a NoOp x2 job).
# Everything else is scripts/slurm_diag.sbatch (one vLLM server, runs back to back, cache reset between).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
SRC_JOB="$1"; shift
SRC=$(grep -E '^/|^runs/' "logs/diag_${SRC_JOB}.runs" | head -1)
[ -n "$SRC" ] && [ -d "$SRC/requests" ] || { echo "no source run with requests/ in logs/diag_${SRC_JOB}.runs"; exit 1; }
echo "replay source (from job $SRC_JOB): $SRC"
exec bash scripts/slurm_diag.sbatch "$@" --set probe.mode=replay_prefix --set "probe.source_run=$SRC"
