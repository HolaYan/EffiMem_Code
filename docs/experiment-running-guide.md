# Running agent and training experiments

## Environment

Use Python >= 3.12 and run from the repository root:

```bash
uv venv -p 3.12 .venv
. .venv/bin/activate
uv pip install -e ".[dev,hf]"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest -q tests
```

CPU tests use synthetic data and mock servers. Some require official evaluator code or cached real-model assets. Fetch the pinned evaluators with `bash scripts/fetch_third_party.sh`; fetch data with `bash scripts/download_data.sh`. Separate scripts handle XL-DocBench PDFs and SlideVQA parquet data. GPU experiments require Linux, CUDA, weights, and a separate vLLM environment. The main paper records vLLM 0.30.0; the local CPU environment is not the original GPU environment.

Slurm scripts set no account or partition: pass `-A`/`-p` to `sbatch`, or set `SB_ACCOUNT`, `SB_PARTITION`, and `SB_GRES` for the `experiments/*.sh` wrappers. Set `VAGENT_SCRATCH` to a large disk for caches. Serve YAMLs and run configs use repository-relative model and media paths (e.g. `runs/vision/<checkpoint>_merged`). Qwen32B uses two L40S GPUs; other main experiments use one. The independent Tables S4-S6 study reports A100 measurements, which cannot be replaced by L40S measurements without relabeling.

## Running experiments

For one run, first start the matching vLLM server:

```bash
python -m vagent.runner run --config configs/runs/v9/mmlb_A_method_kc.yaml   --set subset.shuffle=true --set subset.seed=0 --set subset.limit=200   --set concurrency_per_replica=16
```

On Slurm, the existing scripts start servers and execute matched arms. Preview submissions first:

```bash
DRY_RUN=1 bash experiments/evaluate_qwen8b_main_comparisons.sh
DRY_RUN=1 bash experiments/evaluate_reader_models.sh qwen32b internvl35 gemma3 glm46v
DRY_RUN=1 LABEL_JOBS=example bash experiments/train_and_evaluate_learned_controllers.sh
DRY_RUN=1 bash experiments/evaluate_trace_baseline.sh
DRY_RUN=1 bash experiments/evaluate_cadoc_selfgc_baselines.sh
```

To submit, omit `DRY_RUN=1` and replace `LABEL_JOBS` with actual label-job IDs. The controller script waits for existing label jobs, then submits predictor training and evaluation; it does not generate the labels itself. A missing predictor cannot be replaced by an untrained model. `evaluate_checkpoint_controller_integration.sh` regenerates labels and trains a predictor for each checkpoint; its pooled interface differs from the v11 thumbnail interface.

### Learned-controller prerequisites

1. Collect full-history reference trajectories with `experiments/collect_document_label_trajectories.sh` and `experiments/collect_androtmem_label_trajectories.sh`.
2. Generate replacement-loss labels with `scripts/slurm_labels.sbatch`, supplying the actual trajectory paths through `LABEL_RUNS` and the matched serving configuration. Configure the required datasets and shards explicitly; trajectory collection alone does not produce these labels.
3. Check the input directories in `experiments/train_thumbnail_loss_predictor.sbatch`. They retain historical names and must match the label outputs. The training job waits with `afterany`, so check label-job success and completeness rather than assuming dependencies guarantee valid labels.
4. Supply the label-job IDs through `LABEL_JOBS` to `experiments/train_and_evaluate_learned_controllers.sh`. Review predictor metadata before interpreting the evaluation results.

Inspect vision-LoRA parameters with `python -m vagent.vision.run_train --help`; training and merge scripts are `experiments/vision_*.sbatch`. The independent k16R pipeline uses preparation, OCR, training, selection, HF/vLLM parity, and test stages described in its [guide](compact-visual-memory-running-guide.md), rather than the main agent runner.

## Statistics and saved results

Use the same 200 development items (shuffle, seed 0), hardware, reader checkpoint, serving settings, and stopping protocol within each main comparison. AndroTMem uses first-FINISH; document benchmarks use their respective scorers and the same answer-extraction proxy.

```bash
python -m vagent.profiling.compare   --ref runs/REFERENCE --cand runs/CANDIDATE   --level task --task-score score_first_finish --out runs/comparison
python -m vagent.profiling.resources runs/CANDIDATE   --ref runs/REFERENCE --protocol first_finish
```

These commands illustrate AndroTMem. For documents, omit `--task-score score_first_finish` and use the `full` resource protocol. Resident KV measures shared server-pool occupancy during the task window, not task-exclusive blocks. With precomputed-embedding inputs (pooled tiers), the server prefill-time counter is not valid; do not report it as timing.

This repository contains code and configurations only: no datasets, model weights, splits, calibrations, run outputs, or results. Splits are generated with `experiments/make_splits.py`, and the controller cost model with `python -m vagent.controller.cost_model` (see its docstring).
