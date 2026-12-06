# Running compact visual memory experiments

This implementation was rebuilt from [the method specification](compact-visual-memory-method.md), not copied from the original experiment machine. It reuses feature-injection helpers from `vagent/pvm/reader.py`, `_Block` from `vagent/pvm/encoder.py`, OCR helpers, and the `vagent/trace/transport.py` embedding format.

## Modules

| Module | Responsibility |
|---|---|
| `vagent/k16r/data.py` | Deck indexing, eligibility, development split, OCR and common prompts |
| `pooling.py`, `residual.py` | 4x4 pooling, zero-initialized residual compression, full-R control |
| `reader.py`, `conditions.py` | Frozen reader, feature injection, decoding, teacher forcing, per-condition visual representations |
| `bm25.py`, `selector.py` | BM25, learned features, probe and listwise loss |
| `metrics.py`, `ldu.py` | Scores, cluster bootstrap, interactions, LongDocURL windows |
| `serving.py` | Visual tower, vLLM requests, KV polling and usage |
| `experiments/compact_restore/` | Preparation, training, selection, evaluation, measurement and analysis |
| `tests/test_k16r.py`, `tests/k16r_tiny.py` | CPU mechanism and script tests with a tiny randomly initialized reader |

## Execution order

Inspect each stage's outputs before proceeding. Add `DRY_RUN=1` to preview submissions.

```bash
STAGE=prep   bash experiments/compact_restore/run_pipeline.sh
STAGE=ocr    bash experiments/compact_restore/run_pipeline.sh
STAGE=e0     bash experiments/compact_restore/run_pipeline.sh
STAGE=train  bash experiments/compact_restore/run_pipeline.sh
STAGE=sel    bash experiments/compact_restore/run_pipeline.sh
STAGE=parity bash experiments/compact_restore/run_pipeline.sh
STAGE=test   bash experiments/compact_restore/run_pipeline.sh
```

`prep` builds deck and window indices. `ocr` exports pages and runs RapidOCR in `.venv-ocr`. `e0` checks full and k16 on validation data. `train` fits the compressor, ablations, and selector features. `sel` trains the probe and computes ColQwen2 choices; run the printed learned-selector `--choose` commands as well. `parity` compares HF and vLLM predictions. Freeze the configuration before `test`, then run the printed `analyze.py` command to produce tables and checks.

SlideVQA shards belong in `data/SlideVQA/hf/data/*.parquet`; LongDocURL belongs in `data/LongDocURL/`. Scripts use `runs/v13/`, `data/k16r/`, and OCR caches, all outside version control. Commit only reviewed split identifiers and aggregate statistics. Real weights, OCR models, and dataset files are not bundled.

The Slurm defaults use L40S. If training does not fit, select a suitable A100/H100 allocation through `TRAIN_SB`. A new hardware configuration must be recorded; it cannot reproduce the original A100 resource values by assumption.

## Reproduction inputs and implementation choices

| Item | Historical specification | Current pipeline |
|---|---|---|
| Training inventory | Private unexposed list, 1062 decks | All eligible public training decks, unless `--train-pool` supplies the original inventory |
| Compressor stop | 15000 seconds, yielding 791 steps | Fixed 791 steps and schedule P=1002 |
| Selector feature stop | 10800-second limit | All selected decks |
| Efficiency | Earlier notes used HF peak/time and analytical KV | Follow the current paper: vLLM resident KV, uncached work, and end-to-end time including retrieval and client work |
| Test confirmation | Original experiment results | New runs require a frozen configuration; no completed local reproduction is claimed |

The paper describes approximately **29M trainable compressor parameters**.

## Checks still required on real data and hardware

1. Validate LongDocURL `start_end_idx` indexing and 30-page windows. Try the appropriate `--window-base` and compare with 397 windows / 1167 questions / 264 documents; do not silently force these counts.
2. The original 80-deck validation selection is unavailable. Default to all eligible validation decks or explicitly record a selected subset; `--n-val-decks 80` does not reconstruct the original selection.
3. Gold targets include `<|im_end|>`; join List answers with comma-space for the generation target.
4. `reader.inject` detects the two transformers DeepStack layouts. Earlier checks referenced versions 5.22 and 5.17; these are historical environment notes, not a compatibility guarantee. Rerun parity for the installed version. The shared PVM injection helper used by vision training has a separate compatibility limitation recorded in the cleanup history.
5. The specification uses min_pixels 16384 while the main server uses 3136. Eligible merged grids have sides >=16, so that lower bound should be inactive; verify this during preparation.
6. Validate all four streams through vLLM's embedding interface. Dropping DeepStack changes the reader and is not a valid parity workaround.

## CPU validation

```bash
python -m pytest -q tests/test_k16r.py
```

Tests cover pooling bins, zero-initialization identities, common prompt text, feature influence on the decoder, greedy/teacher-forced consistency, KL/CE updates, selectors, BM25, metrics, bootstrap, script execution, and resume behavior. They validate mechanics, not the numerical claims of Tables S4-S6.
