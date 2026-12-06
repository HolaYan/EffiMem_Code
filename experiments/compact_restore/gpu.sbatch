#!/bin/bash
#SBATCH --job-name=va-v13
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/v13_%x_%j.log
# v13 (Sec. 4.5 reproduction): one GPU, runs `.venv/bin/python <script> <args>` from the repo root.
#   sbatch --job-name=va-v13-k16r experiments/compact_restore/gpu.sbatch experiments/compact_restore/train_k16r.py --name k16r ...
# Training needs the most memory (teacher forward over 20 native pages + student backward); if an L40S (48 GB) runs
# out of memory, submit to an A100/H100 partition instead (override --partition/--gres/--account on the sbatch line).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
SCRATCH_DIR="${VAGENT_SCRATCH:-$PWD}"
export HF_HOME=$SCRATCH_DIR/.huggingface HF_HUB_OFFLINE=1 XDG_CACHE_HOME=$SCRATCH_DIR/.cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
nvidia-smi -L
echo "+ $*"
.venv/bin/python "$@"
