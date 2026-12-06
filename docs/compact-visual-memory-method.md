# Trained compact visual memory: k16R and page restoration

This document describes the independent compact-visual study in Tables S4-S6 of the current paper. The current implementation is under `vagent/k16r/` and `experiments/compact_restore/`. References to original-machine scripts in the historical version are provenance, not available entry points. Page indices are zero-based in code and one-based in displayed prompts.

## 1. Reader and input protocol

- Reader: `Qwen/Qwen3-VL-8B-Instruct`, bf16, entirely frozen; 36 decoder blocks, 27 vision blocks, DeepStack taps 8/16/24.
- Resolution: smart resize with factor 32, max_pixels 1003520, min_pixels 16384.
- Encode each page separately, once per deck. The last two pages stay native; pages 0 through n-3 are retired. This partition is independent of the question.
- RapidOCR lines require score >= 0.5. Group into reading order, deduplicate, join with newlines, and cap at 4000 characters per page using `ocr_distill`.
- Every condition uses identical text. System: `You read a slide deck one page at a time and then answer a question about it. Answer with a short phrase.` First user message: `Question: {q}`. Each page then has a user message with `[page j+1, its text:\n{ocr}]` for a retired page with OCR, otherwise `[page j+1]`, followed by its visual content. Final user message: `Answer the question.` Apply the chat template and generation prompt.
- Expand one `<|image_pad|>` per image into its actual token count; supply `mm_token_type_ids`. Native pages use their native grid; k16 uses pre-merge `image_grid_thw=[1,8,8]`, corresponding to 4x4 merged tokens.
- Inject precomputed base and three DeepStack streams through `get_image_features`. Greedy decoding uses at most 128 new tokens; strip decoded output after removing special tokens.
- Eligibility: n > 2, all pages available, nonempty evidence wholly within the retired pages, and minimum merged-grid side >= 16 for every page.

## 2. Retired-page representations

Each merged token concatenates the final merger output and three DeepStack streams: 4 x 4096 = 16384 dimensions. k16 is 4x4 adaptive average pooling on the merged h-by-w grid. Bin i spans `i*h//4 : ((i+1)*h+3)//4`; columns follow the same rule.

The residual compressor is `m = k16 + alpha * delta(k16, native)`, with alpha = 1:

```text
q  = Linear(LN(k16),    16384 -> 512) + type_emb[0]
kv = Linear(LN(native), 16384 -> 512) + type_emb[1]
2 blocks: width 512, 8 attention heads, MLP 2048, GELU, pre-LN
    q += SelfAttn(LN(q)); q += CrossAttn(LN(q), kv); q += MLP(LN(q))
delta = Linear(LN(q), 512 -> 16384)
```

Type embeddings start at zero; the final projection's weights and bias start at zero, so k16R initially equals k16 exactly. Cross-attention covers the entire native page without a local mask. The paper reports approximately **29M trainable parameters** for the shared residual compressor. Compute delta in fp32, then cast it to the visual-feature dtype before addition.

Restore-1 replaces one retired page with native features and its native grid, retaining identical text and chronological position. Retired native features are cached on CPU and transferred back as needed. Other retired pages remain k16 or k16R, depending on the condition.

## 3. Training data

Source: the 53 training parquet shards of `NTT-hil-insight/SlideVQA`. The original private eligibility inventory had 1077 candidates, yielding 1062 decks and 4885 questions after filtering. If that inventory is unavailable, use all eligible public training decks and explicitly report the difference.

Select 60 development decks with `random.Random(51).sample(sorted(decks), 60)`; the original inventory yielded 261 development questions and 1002 training decks / 4624 questions. Validation, test, and LongDocURL never enter training.

## 4. Compressor training

The teacher is the frozen full-history reader with OCR plus native retired-page features under no_grad. The student uses OCR plus k16R for all retired pages, without restoration. Teacher and student text and target must match; record `text_sha256`.

Target: the gold answer followed by `<|im_end|>`, teacher-forced after the generation prompt. Use fp32 logits at target positions:

```text
L = KL(teacher || student), averaged over target tokens
    + 0.25 * CE(student, gold)
```

One optimizer step processes one deck; backpropagate each question's loss divided by the number of questions in that deck. Shuffle decks once with Random(51). AdamW: learning rate 2e-4, weight decay 0, gradient clipping 1.0, seed 51. Schedule:

```text
min(1, (s+1)/30) * 0.5 * (1 + cos(pi * min(s,P)/P)), P = 1002
```

The reader is in train mode with gradient checkpointing (`use_reentrant=False`), but its weights remain frozen. The original 15000-second limit produced 791 updates; the reimplementation fixes **791 steps**, including ablations, with P=1002. The original reference checkpoint was identified by the abbreviated SHA-256 `68117bbe...586b`; it is not distributed here.

## 5. Page selectors

### 5.1 Learned-1 and BM25

Run the frozen reader on the k16 prompt without the target. At zero-based decoder blocks 17 and 26 (`round(f*36)-1`, f in {0.5,0.75}), concatenate each retired page's mean visual-token state and its following `<|vision_end|>` state. The two layers yield 16384 features, stored in fp16. Add two scalars: BM25 divided by the maximum score within the deck (use divisor 1 when zero), and relative position `j/max(n_ret-1,1)`.

BM25 uses the question as query and retired-page OCR as documents, lowercase `[a-z0-9]+` tokenization, k1=1.5, b=0.75, and deck-local `idf=log(1+(n-df+0.5)/(df+0.5))`. Use avgdl=1 for an empty corpus. Ties select the earlier page.

Probe: LN -> Linear(16384,256) -> GELU -> Dropout(0.1) -> Linear(256,1), plus a linear term over the two scalars. Minimize `-log(sum softmax(scores) over gold retired pages)`, averaged over questions. AdamW: lr 1e-3, weight decay 0.01, batch 32, 40 epochs, torch seed 52 and Random(52) shuffling. Choose the earliest epoch with maximum development hit@1; the original run selected epoch 25 (`8f9dae42...79ec`).

The original feature extraction processed development decks first, then shuffled training decks, with a 10800-second cap. This reimplementation extracts all selected decks without that wall-clock cap; record the difference.

### 5.2 ColQwen2

Use frozen `vidore/colqwen2-v1.0-hf` at revision `ddc07d2317c80f75fc742b7362ee9ad1912908f9`, transformers `ColQwen2ForRetrieval`, bf16, default processor, 128-dimensional multivectors. Query with question text, score retired-page images by MaxSim, and select top-1 with earlier-page tie breaking.

As specified in the current paper, end-to-end time includes the separate ColQwen2 process, including page encoding and query scoring. Record its resource use explicitly.

## 6. Evaluation

SlideVQA test: 397 eligible decks / 2068 questions in the original study. Its earlier validation subset had 80 decks / 429 questions, with an unavailable selection recipe. Freeze settings before test confirmation.

LongDocURL-FT is zero-shot. Retain answerable Figure/Table questions with String, Integer, Float, or List answers. Use official 30-page consecutive windows, group by (doc_no, start), require all evidence in the first 28 pages, and reject windows containing a merged-grid side below 16. Render with PyMuPDF at `zoom=min(4,sqrt(1003520/area))`, JPEG quality 90. Original counts: 397 windows / 1167 questions / 264 documents. The starting-index convention needs validation; `--window-base` makes it explicit.

Metrics:

- SlideVQA EM and token F1: lowercase, remove punctuation and articles a/an/the, normalize whitespace.
- LongDocURL score: MMLongBench-Doc `eval_score(gold,pred,fmt) * 100`, using `VAGENT_MMLONGBENCH_DOC_DIR` if necessary. Empty outputs and scoring exceptions receive zero. List gold uses `repr(list)` for the scorer and comma-separated text for EM. Integer formats use Int when `int()` succeeds, otherwise Float if numeric, else Str.
- Gold NLL: mean CE on the teacher-forced gold target under each condition.
- Paired cluster bootstrap: 10000 samples, seed 0; cluster by SlideVQA deck or LongDocURL doc_no.

Conditions: full (OCR plus native features), k16, k16R without restoration, bm25-1 / learned-1 / colqwen-1 over k16, oracle-1, and each selector with k16R for other retired pages. The default combination is **colqwen-1 + k16R**. All conditions encode every page.

Ablations use the same deck order, 791 steps, and P=1002: k16R-KL sets CE weight to zero; k16R-O uses an oracle teacher (native evidence pages, k16 for other retired pages) with KL only; k16R-OC adds 0.25 CE and was development-only; full-R uses native queries and keys and initially matches the teacher; learned-1 + X freezes learned choices while varying the other pages' representation.

Tables S4-S5 use vLLM serving on one A100 80 GB. KV is measured resident server KV; U counts uncached prompt tokens; Time is end-to-end per question, including HF-side client work and page selection. Report ratios against the matched full-history condition. Analytical KV estimates and HF peak allocated memory are separate diagnostics and must not replace these measurements.

## 7. Current entry points

| Step | Entry point |
|---|---|
| Data and windows | `experiments/compact_restore/prep_slidevqa.py`, `prep_ldu.py` |
| OCR | `experiments/compact_restore/dump_pages.py`, `experiments/svqa_ocr.py` |
| Compression | `experiments/compact_restore/train_k16r.py`, `vagent/k16r/residual.py` |
| Learned selection | `experiments/compact_restore/selector_features.py`, `train_selector.py` |
| Retrieval | `experiments/compact_restore/colqwen_select.py` |
| Evaluation and serving | `experiments/compact_restore/evaluate.py`, `measure_vllm.py` |
| Analysis | `experiments/compact_restore/analyze.py`, `compare_preds.py` |

See [the operational guide](compact-visual-memory-running-guide.md) for execution order and unresolved parity checks.
