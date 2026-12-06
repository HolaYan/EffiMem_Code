# Experiment entry points

Scripts are named by their purpose. Historical numeric prefixes were script identifiers, and version prefixes denoted research iterations rather than required execution order. Configuration paths and run identifiers keep their historical names.

| Entry point | Purpose |
|---|---|
| `collect_document_label_trajectories.sh`, `collect_androtmem_label_trajectories.sh` | Full-history reference trajectories for predictor labels |
| `evaluate_qwen8b_main_comparisons.sh` | Qwen3-VL-8B full-history, text-memory, and pooled-memory comparisons |
| `rerun_pooled_memory_comparisons.sh` | Pooled-memory reruns after the embedding-input fix |
| `sweep_memory_budget.sh` | Memory-budget sensitivity |
| `evaluate_reader_models.sh` | Comparisons across reader models |
| `evaluate_fifo_thumbnail_controls.sh` | FIFO, thumbnail, and full-history-with-text controls |
| `train_and_evaluate_learned_controllers.sh` | Predictor training, joint and serial controllers, sensitivity, and ablations |
| `evaluate_adapted_baseline_controls.sh` | Baselines adapted to the shared controller interface |
| `evaluate_trace_baseline.sh`, `evaluate_cadoc_selfgc_baselines.sh` | External baseline reproductions |
| `evaluate_checkpoint_controller_integration.sh` | Checkpoint-specific labels, pooled-interface predictors, and controller evaluation |
| `rerun_readers_after_numeric_action_fix.sh` | AndroTMem reader reruns after numeric action parsing was fixed |
| `generate_controller_configs.py` | Generate controller, ablation, sensitivity, and adapted-baseline configurations |
| `train_thumbnail_loss_predictor.sbatch` | Train the thumbnail-interface loss predictor |
| `train_checkpoint_pooled_loss_predictor.sbatch` | Train a reader checkpoint's pooled-interface loss predictor |
| `vision_*` | Vision-LoRA training, sensitivity, and merge |
| `compact_restore/run_pipeline.sh` | Independent k16R compression and page-restoration pipeline |
| `androtmem_finish_analysis/` | AndroTMem completion and first-FINISH analysis |
| `make_splits.py`, `evaluate_held_out_split.sh` | Dataset splits and held-out confirmation runs |

`common.sh` supports `DRY_RUN=1` to print submission commands. Submissions are logged to `submitted.tsv` (local, not tracked). Real experiments require data, models, evaluators, and cluster configuration.
