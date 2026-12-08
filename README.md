# EffiMem: Efficient Multimodal Agent Memory through Joint Fidelity and Cache Optimization

[Project Website](https://holayan.github.io/EffiMem_Code/) &nbsp;|&nbsp; [Paper](https://arxiv.org/abs/2612.08451) &nbsp;|&nbsp; [PDF](https://arxiv.org/pdf/2612.08451) &nbsp;|&nbsp; [Code](https://github.com/HolaYan/EffiMem_Code) &nbsp;|&nbsp; [Citation](#citation)

*Contact: Hongjun Liu (New York University), lh3862@nyu.edu. Questions and issues are welcome.*

<p align="center"><img src="assets/overview.png" width="100%" alt="EffiMem overview"></p>

**EffiMem** manages the visual history of long-horizon multimodal agents. Each past observation stays in its original slot and is kept at a chosen fidelity: the full image, a pooled visual tier plus text, text only, or a placeholder. A planner chooses those fidelities and the earliest rewrite boundary together, trading off predicted decision loss against serving cost, so the unchanged cached prefix is reused and the suffix is rebuilt once. The framework has three parts:

- **(a) Compression-conditioned vision adaptation.** A vision LoRA is trained on mixed history budgets while the base model stays frozen and the current observation stays at full resolution.
- **(b) Loss-guided fidelity and rewrite planning.** Checkpoint-specific replacement-loss and serving-cost models drive a joint planner over historical fidelity and the earliest edit.
- **(c) Cache-aware execution.** Rewrites are applied in place, the unchanged prefix is reused, and the suffix is rebuilt once before the fixed reader is called.

## Results

<p align="center"><img src="assets/tradeoff.png" width="60%" alt="Quality-memory trade-off on AndroTMem-Bench"></p>

Quality–memory trade-off: first-FINISH completion versus historical-token savings on AndroTMem-Bench replay episodes (Qwen3-VL-8B, 200 episodes). Savings are relative to full history; the dashed arrow points toward higher values on both axes.

## Case study

<p align="center"><img src="assets/case_study.png" width="100%" alt="AndroTMem-Bench case study"></p>

A 48-step AndroTMem-Bench task: search for hotels in Xi'an within a price range, share two of them through WeChat, and send a note. **(a)** Reference screenshots along the workflow. **(b)** Retained-observation and current-screen tokens over the replay under the learned joint controller (8K history budget); triangles mark history rewrites.

## Code map

| Paper component | Code |
|---|---|
| Fixed-batch memory controller (EffiMem-FB) | `vagent/memory/history_text.py` |
| Pooled visual tiers (final + DeepStack streams) | `vagent/memory/history_pool.py`, `vagent/vision/` |
| Compression-conditioned vision LoRA | `vagent/vision/`, `experiments/vision_*.sbatch` |
| Replacement-loss labels and predictor | `vagent/labels/`, `vagent/controller/predictor.py` |
| Serving-cost model | `vagent/controller/cost_model.py` |
| Joint and serial planners | `vagent/memory/history_learned.py`, `vagent/controller/` |
| Baselines (TRACE, CADOC, Self-GC, FIFO, thumbnails) | `vagent/memory/history_trace.py`, `history_cadoc.py`, `history_selfgc.py`, `protocol_policies.py` |
| Agent runtime, environments, scorers | `vagent/runner.py`, `vagent/envs/`, `vagent/eval/` |
| Resource accounting and paired statistics | `vagent/profiling/` |
| Compact visual memory study (k16R + restore-1, supplementary) | `vagent/k16r/`, `experiments/compact_restore/` |

## Installation

Python 3.12 or newer; run everything from the repository root.

```bash
uv venv -p 3.12 .venv && . .venv/bin/activate
uv pip install -e ".[dev,hf]"
bash scripts/fetch_third_party.sh          # pinned official evaluators (AndroTMem, MMLongBench-Doc)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest -q tests   # CPU tests on synthetic data and a mock server
```

GPU experiments serve the reader with vLLM in a separate environment (`.venv-vllm`; the paper used vLLM 0.30.0) on NVIDIA L40S GPUs.

## Data

This repository contains code and configurations only. It ships no datasets, splits, model weights, adapters, calibrations, run outputs, or results.

```bash
bash scripts/download_data.sh                  # AndroTMem-Bench, MMLongBench-Doc, XL-DocBench metadata, SlideVQA annotations
python scripts/fetch_xldocbench_pdfs.py        # XL-DocBench source PDFs
python experiments/make_splits.py configs/runs/{mmlb_doc_dev,longdocurl_full,xldocbench_full,androtmem_agent_dev}.yaml
```

LongDocURL is downloaded from Hugging Face (`dengchao/LongDocURL`) into `data/LongDocURL`. Dataset paths are set in `configs/datasets/*.yaml`. `make_splits.py` writes the cluster-level dev / train / test splits to `configs/splits/`, and run configs refer to them by path.

## Running experiments

Each run pairs a run config (`configs/runs/`) with a vLLM serve config (`configs/serve/`). A single run, with the matching server already up:

```bash
python -m vagent.runner run --config configs/runs/v9/mmlb_A_method_kc.yaml \
  --set subset.shuffle=true --set subset.seed=0 --set subset.limit=200
```

On Slurm, the scripts in `experiments/` start the servers and run matched arms. Slurm scripts set no account or partition: pass `-A` / `-p` to `sbatch`, or set `SB_ACCOUNT`, `SB_PARTITION`, and `SB_GRES` for the wrappers. Set `VAGENT_SCRATCH` to a large disk for caches. Add `DRY_RUN=1` to print the submissions without sending them.

| Step | Entry point |
|---|---|
| 1. Vision LoRA training and merge | `experiments/vision_train.sbatch`, `experiments/vision_merge.sbatch` |
| 2. Fixed-batch controller vs. full history | `experiments/evaluate_qwen8b_main_comparisons.sh` |
| 3. Reference trajectories for labels | `experiments/collect_{androtmem,document}_label_trajectories.sh` |
| 4. Replacement-loss labels | `scripts/slurm_labels.sbatch` |
| 5. Serving-cost model | `python -m vagent.controller.cost_model fit --runs ... --out configs/controller/<name>.json` |
| 6. Predictor training and learned controllers | `experiments/train_and_evaluate_learned_controllers.sh` |
| 7. Controller with an adapted reader | `experiments/evaluate_checkpoint_controller_integration.sh` |
| 8. Baselines | `experiments/evaluate_{trace_baseline,cadoc_selfgc_baselines,adapted_baseline_controls,fifo_thumbnail_controls}.sh` |
| 9. Other readers, budget sweep, held-out split | `experiments/evaluate_reader_models.sh`, `sweep_memory_budget.sh`, `evaluate_held_out_split.sh` |
| Compact visual memory study | `experiments/compact_restore/run_pipeline.sh` ([guide](docs/compact-visual-memory-running-guide.md)) |

Paired comparisons and resource ratios against a full-history reference:

```bash
python -m vagent.profiling.compare --ref runs/REFERENCE --cand runs/CANDIDATE \
  --level task --task-score score_first_finish --out runs/comparison
python -m vagent.profiling.resources runs/CANDIDATE --ref runs/REFERENCE --protocol first_finish
```

AndroTMem uses the first-FINISH rule: the agent's first FINISH ends the task. For documents, omit `--task-score` and use `--protocol full`. More detail is in the [experiment guide](docs/experiment-running-guide.md) and the [runtime architecture notes](docs/agent-runtime-architecture.md).

## Repository layout

```text
vagent/          agent runtime, memory policies, controllers, vision LoRA, scorers, profiling
configs/         datasets, vLLM serve configs, run configs (grouped by experiment stage)
experiments/     experiment, training, and analysis entry points
scripts/         data download, serving, Slurm wrappers, analysis helpers
docs/            reproduction and design notes
tests/           CPU tests with synthetic data and a mock vLLM server
assets/          figures for this README
```

## Citation

```bibtex
@misc{liu2026effimem,
  title         = {EffiMem: Efficient Multimodal Agent Memory through Joint Fidelity and Cache Optimization},
  author        = {Liu, Hongjun and Chen, Shuyu and Sun, Kaiser and Li, Ruohao and Zhao, Chen},
  year          = {2026},
  eprint        = {2612.08451},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2612.08451},
  url           = {https://arxiv.org/abs/2612.08451}
}
```

## Acknowledgements

This code builds on [AndroTMem-Bench](https://github.com/CVC2233/AndroTMem), [MMLongBench-Doc](https://github.com/mayubo2333/MMLongBench-Doc), LongDocURL, XL-DocBench, SlideVQA, [vLLM](https://github.com/vllm-project/vllm), and the [OpenHands SDK](https://github.com/All-Hands-AI/OpenHands). Benchmarks and models are subject to their own licenses.
