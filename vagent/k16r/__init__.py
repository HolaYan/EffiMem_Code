"""Trained compressed visual memory: query-time page restoration + a residual compressor (paper Sec. 4.5, v13).

Clean re-implementation of the reproduction spec docs/compact-visual-memory-method.md on top of the existing PVM pieces
(vagent/pvm/reader.py feature injection, vagent/pvm/encoder.py _Block, vagent/pvm/data_slidevqa.py parquet reader,
vagent/memory/ocr_text.py RapidOCR + distillation).

    data.py      decks from HF parquet (SlideVQA, or the LongDocURL-FT parquet written by ldu.py), qualification,
                 train/dev split, OCR page texts, the shared prompt (text identical across conditions)
    pooling.py   k16: 4x4 adaptive average pooling of a page's merged grid (base + 3 DeepStack streams)
    residual.py  ThumbResidual (k16R; also full-R when queried with the native tokens)
    reader.py    VisionReader: frozen Qwen3-VL-8B, deck encoding, per-condition inputs, greedy answer, target logits,
                 gold NLL, hidden states for the selector
    conditions.py  condition names -> per-page visual representation
    bm25.py      BM25 over the retired pages' OCR text (bm25-1 and the selector's scalar feature)
    selector.py  learned-1 probe (features, model, listwise loss)
    metrics.py   SlideVQA EM / F1, LongDocURL-FT score (MMLongBench-Doc eval_score), paired clustered bootstrap
    ldu.py       LongDocURL-FT construction (Figure/Table questions, official 30-page windows, rendering)
"""
