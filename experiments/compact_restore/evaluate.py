"""Step 5 (v13): evaluate conditions on SlideVQA val/test or LongDocURL-FT with the HF reader (docs/compact-visual-memory-method.md §6).

Every condition encodes every page; the prompt text is identical across conditions (checked per question with the
reader's text signature). Conditions (vagent/k16r/conditions.py):
    full  k16  k16r  bm25-1  learned-1  colqwen-1  oracle-1  <S>-1+<R>  <R>  full-r
Selectors: bm25 and oracle (the earliest gold evidence page) are computed here; learned / colqwen choices come from
train_selector.py --choose / colqwen_select.py (--choices learned=PATH colqwen=PATH). Residual checkpoints:
--residual k16r=PATH [k16r-kl=PATH k16r-o=PATH full-r=PATH ...].

Per question and condition: greedy answer (<= 128 new tokens), EM / F1 (SlideVQA) or score / EM (LongDocURL-FT),
answer length, gold NLL (teacher-forced answer + <|im_end|>), prompt length and visual tokens, the restored page and
whether it is gold, and HF timings (write = deck encode + the memories this condition needs, per question; render =
building the prompt; read = generation). The paper's efficiency columns come from the vLLM measurement
(measure_vllm.py, plan-v13 §4); the HF timings are kept for reference only.

    python experiments/compact_restore/evaluate.py --data slidevqa --index data/k16r/slidevqa_test_index.json --root data/SlideVQA \
        --ocr data/ocr_cache/k16r_slidevqa_test_rapidocr.json --conditions full,k16,k16r,bm25-1,learned-1,colqwen-1,\
learned-1+k16r,colqwen-1+k16r --residual k16r=runs/v13/k16r/k16r.pt --choices learned=... colqwen=... \
        --out runs/v13/eval/svqa_test

Resumable: rows already in <out>/rows.jsonl (deck, condition) are skipped. The first deck is run once as warm-up
(not recorded).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compact_restore.common import Timer, env_info, git_rev, jsonl_append, load_reader, read_jsonl  # noqa: E402


def score_row(data: str, pred: str, q) -> dict:
    from vagent.k16r import metrics as M
    if data == "slidevqa":
        em, f1 = M.em_f1(pred, q.answer)
        return {"em": em, "f1": f1}
    raw = q.extra.get("answer_raw", q.answer)
    return {"score": M.ldu_score(pred, raw, q.answer_format), "em": M.ldu_em(pred, raw)}


def choose(sel: str, q, deck, texts, choices: dict) -> int:
    from vagent.k16r import bm25
    if sel == "bm25":
        return bm25.top1(bm25.scores(q.question, [texts.get(j, "") for j in deck.retired]))
    if sel == "oracle":
        return min(q.evidence) - 1
    c = choices.get(sel, {}).get(q.qa_id)
    if c is None:
        raise KeyError(f"no {sel} choice for question {q.qa_id} (pass --choices {sel}=PATH)")
    return int(c)


def mems_used(c) -> set:
    """Memories a condition computes at write time (timing only): none for full, full-R alone, else k16 (+ R)."""
    if c.mem == "native":
        return set()
    if c.mem == "full-r":
        return {"full-r"}
    return {"k16", c.mem}


def run_deck(reader, deck, conds, residuals, ocr, choices, a, record=True, out_path=None, done=frozenset()):
    import torch

    from vagent.k16r import conditions as C
    from vagent.k16r import data as D
    todo = [c for c in conds if (deck.name, c.name) not in done]
    if not todo:
        return
    texts = D.page_texts(ocr, deck.name, deck.n)
    with Timer() as t_enc, torch.no_grad():
        pages = reader.encode_pages(deck.pages)
    mem_names = {c.mem for c in todo if c.mem not in ("native",)}
    mem, t_mem = {}, {}
    with Timer() as tk, torch.no_grad():
        mem.update(C.deck_memories(pages, set(), residuals, reader.device))
    t_mem["k16"] = tk.s
    for name in mem_names - {"k16"}:
        with Timer() as tm, torch.no_grad():
            mem.update({name: C.deck_memories(pages, {name}, residuals, reader.device)[name]})
        t_mem[name] = tm.s
    if a.offload:   # restore-1 brings a page back from CPU (as in the original runs)
        for j in deck.retired:
            pages[j].feats = pages[j].feats.to("cpu")
    nq = len(deck.questions)
    sig = None
    for c in todo:
        for q in deck.questions:
            restore = choose(c.selector, q, deck, texts, choices) if c.selector else None
            with Timer() as tr, torch.no_grad():
                feats, grids, info = C.page_inputs(c, pages, mem, restore)
                inp = reader.build(q.question, texts, feats, grids)
            s = reader.text_signature(inp)
            if a.check_text:
                key = (deck.name, q.qa_id)
                sig = a._sigs.setdefault(key, s)
                assert sig == s, f"text differs across conditions for {key}"
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            with Timer() as tg:
                pred, n_gen = reader.generate(inp, a.max_new_tokens)
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else None
            nll = reader.nll(inp, q.answer) if a.nll else None
            if not record:
                continue
            row = {"qa_id": q.qa_id, "deck": deck.name, "cluster": deck.cluster, "cond": c.name, "pred": pred,
                   **score_row(a.data, pred, q), "n_gen_tokens": n_gen, "pred_words": len(pred.split()),
                   "gold_nll": nll, "n_prompt": inp.n_prompt, "n_visual": int(sum(f.shape[0] for f in feats)),
                   "restored": info["restored"],
                   "restored_is_gold": (info["restored"] + 1 in q.evidence) if info["restored"] is not None else None,
                   "t_write": (t_enc.s + sum(t_mem.get(m, 0.0) for m in mems_used(c))) / nq,
                   "t_render": tr.s, "t_read": tg.s, "peak_read_gb": peak, "text_sig": s[:16]}
            jsonl_append(out_path, row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["slidevqa", "ldu"], default="slidevqa")
    ap.add_argument("--index", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--conditions", required=True)
    ap.add_argument("--residual", nargs="*", default=[], help="NAME=PATH")
    ap.add_argument("--choices", nargs="*", default=[], help="SELECTOR=PATH (learned / colqwen)")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--no-nll", dest="nll", action="store_false")
    ap.add_argument("--offload", action="store_true", help="retired native features to CPU after the write phase")
    ap.add_argument("--no-check-text", dest="check_text", action="store_false")
    ap.add_argument("--max-decks", type=int, default=None, help="smoke tests only")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a._sigs = {}
    from vagent.k16r import conditions as C
    from vagent.k16r import data as D
    from vagent.k16r import residual as R
    conds = [C.parse(x) for x in a.conditions.split(",") if x.strip()]
    residuals = {}
    for spec in a.residual:
        name, path = spec.split("=", 1)
        residuals[name] = R.load(path, a.device)
    choices = {}
    for spec in a.choices:
        name, path = spec.split("=", 1)
        choices[name] = json.load(open(path))["choices"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    done = {(r["deck"], r["cond"]) for r in read_jsonl(rows_path)}
    store = D.DeckStore(a.index, root=a.root)
    ocr = D.load_ocr(a.ocr)
    reader, _ = load_reader(a.model, a.device)
    names = sorted(store.names())[:a.max_decks] if a.max_decks else sorted(store.names())
    meta = {"args": {k: v for k, v in vars(a).items() if not k.startswith("_")}, "env": env_info(), "git": git_rev(),
            "residual_sha256": {k: R.file_sha256(v.split("=", 1)[1]) for k, v in
                                ((s.split("=", 1)[0], s) for s in a.residual)},
            "n_decks": len(names), "n_questions": sum(len(store.index[n]["questions"]) for n in names)}
    json.dump(meta, open(out / f"run_{int(time.time())}.json", "w"), indent=1)
    if names:   # warm-up on the first deck, not recorded
        run_deck(reader, store.get(names[0]), conds[:1], residuals, ocr, choices, a, record=False)
    t0 = time.time()
    for k, name in enumerate(names):
        run_deck(reader, store.get(name), conds, residuals, ocr, choices, a, out_path=rows_path, done=done)
        if (k + 1) % 10 == 0:
            print(f"{k + 1}/{len(names)} decks, {time.time() - t0:.0f}s", flush=True)
    print(f"done -> {rows_path}")


if __name__ == "__main__":
    main()
