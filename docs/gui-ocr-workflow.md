# GUI screenshot OCR workflow

This is an auxiliary source-substitution study, not a replacement for the paper's declared UI-XML setting. `hist_text` supports `text_source: xml|ocr` (default xml); `old: ocr_text` is shorthand for XML-style replacement using OCR. The same template and character cap are used, but OCR does not invent XML-only app identifiers or input/checked markers.

OCR cannot be combined with XML-dependent convert, w_text, or oracle_state options. Precompute OCR into a cache; a missing or mismatched cache must fail rather than silently fall back to XML. `vagent/memory/ocr_text.py` provides ordering, confidence filtering, deduplication, truncation, stores, and engine adapters.

## Workflow

1. Use a separate `.venv-ocr` for the chosen PaddleOCR or RapidOCR engine and its compatible dependencies. Record engine/model versions and hashes.
2. Run `experiments/ocr_precompute.sbatch` or its Python entry point to build per-task caches. Server/mobile engine selection is configurable.
3. Inspect quality with `python experiments/ocr_quality.py --ocr CACHE --limit 200 --shuffle --seed 0 --out runs/ocr_quality` and manually review the generated examples.
4. Run a configuration with `policy_cfg.text_source: ocr` and its XML twin on the same sample. Check unmatched content, expected_mismatch flags, historical-text tokens, and identical retained images.

Source conversion leaves the ordinary XML default unchanged. SlideVQA/k16R uses the separate `experiments/svqa_ocr.py` workflow.

## Validation scope

`tests/test_ocr_text.py` covers reading order, deduplication, confidence/length filters, cache identity, engine result parsing, configuration equivalence, mock-server ledger behavior, missing-cache failures, and the precomputation/readout machinery. Synthetic multilingual fixtures remain semantically unchanged. Real OCR quality, throughput, model downloads, and cluster GPU compatibility require separate validation.
