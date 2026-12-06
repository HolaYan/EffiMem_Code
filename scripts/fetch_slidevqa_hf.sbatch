#!/bin/bash
#SBATCH --job-name=va-svqa_hf
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/svqa_hf_%j.log
# SlideVQA with images from the (gated) HF dataset NTT-hil-insight/SlideVQA: 77 parquet shards (~11 GB) with the
# slide images inside -> data/SlideVQA/hf/ (a few files: the scratch inode quota is nearly full, so no per-slide JPGs).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download("NTT-hil-insight/SlideVQA", repo_type="dataset", local_dir="data/SlideVQA/hf",
                      allow_patterns=["data/*.parquet", "README.md", "LICENSE"], max_workers=4)
print("done", p)
PY
ls data/SlideVQA/hf/data | wc -l; du -sh data/SlideVQA/hf
