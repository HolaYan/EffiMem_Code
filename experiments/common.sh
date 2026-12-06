# Shared settings for the 2026-10-02 experiment scripts (sourced by every NN_*.sh; run those from anywhere).
# Override any variable on the command line, e.g.
#   DRY_RUN=1 bash experiments/evaluate_qwen8b_main_comparisons.sh     # print the sbatch commands only
#   LIMIT=5 bash experiments/evaluate_qwen8b_main_comparisons.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

: "${SERVE1:=configs/serve/qwen3vl8b_dev1.yaml}"  # 1 replica on 1 L40S: concurrency_per_replica = total concurrency
: "${CONC:=16}"                                     # step 0 (MMLB) ran at 16; keep it for comparability
: "${LIMIT:=200}"                                   # same shuffled sample in every run (seed 0)
: "${DRY_RUN:=0}"

ATM=configs/runs/androtmem_agent_dev.yaml           # AndroTMem NoOp
MMLB=configs/runs/mmlb_doc_dev.yaml                 # MMLB NoOp
SUBSET=(--set subset.shuffle=true --set subset.seed=0 --set "subset.limit=$LIMIT")
TEACHER=(--set probe.mode=teacher)
JOBS_LOG="experiments/submitted.tsv"
# Where jobs go: set SB_ACCOUNT / SB_PARTITION / SB_GRES for your cluster (sbatch headers request 1 L40S).
# Keep a whole comparison group (conditions + its reference runs) on ONE hardware type: numerics differ
# across GPUs and the step-probe noise floor is +-0.002. E.g. the post-P0 MMLB group on H200:
#   SB_ACCOUNT=<account> SB_PARTITION=<h200 partition> SB_GRES=gpu:h200:1
SB_OVERRIDES=()
[ -n "${SB_ACCOUNT:-}" ] && SB_OVERRIDES+=(--account="$SB_ACCOUNT")
[ -n "${SB_PARTITION:-}" ] && SB_OVERRIDES+=(--partition="$SB_PARTITION")
[ -n "${SB_GRES:-}" ] && SB_OVERRIDES+=(--gres="$SB_GRES")

# submit <tag> <time limit> <run yaml...> [--set k=v ...]
# One slurm_diag job = one vLLM server on 1 GPU; the yamls run back to back with the prefix cache
# emptied in between. Every run gets run_tag=<tag> (run dir name: <config name>_<tag>_<time>_<hash>).
submit() {
  local tag=$1 time=$2; shift 2
  local cmd=(sbatch --parsable --job-name="va-$tag" --time="$time" "${SB_OVERRIDES[@]}" scripts/slurm_diag.sbatch "$@" --set "run_tag=$tag")
  echo "+ DIAG_SERVE=$SERVE1 ${cmd[*]}"
  [ "$DRY_RUN" = 1 ] && return 0
  local jid
  jid=$(DIAG_SERVE="$SERVE1" "${cmd[@]}")
  jid=${jid%%;*}
  printf '%s\t%s\t%s\n' "$(date -Is)" "$jid" "$tag" >> "$JOBS_LOG"
  echo "  -> job $jid ($tag); its run dirs are listed in logs/diag_${jid}.runs when done"
}
