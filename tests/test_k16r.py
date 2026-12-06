"""CPU tests for vagent/k16r and experiments/compact_restore (tiny random Qwen3-VL from tests/k16r_tiny.py, synthetic decks).

They check the mechanics the reproduction depends on (pooling bins, zero-init residual, identical prompt text across
conditions, injected features reach the decoder, KL/CE training moves the module, selector loss, BM25, metrics,
bootstrap, the end-to-end scripts). They do not say anything about quality: that is E0-E2 on the real model.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import k16r_tiny as T  # noqa: E402

from vagent.k16r import bm25, conditions as C, data as D, metrics as M, pooling, selector as S  # noqa: E402
from vagent.k16r.reader import VisionReader, image_spans  # noqa: E402
from vagent.k16r.residual import ThumbResidual  # noqa: E402


@pytest.fixture(scope="module")
def reader():
    proc = T.processor()
    m = T.model(proc.tokenizer)
    return VisionReader(m, proc, device="cpu", dtype=torch.float32)


@pytest.fixture(scope="module")
def deck_pages(reader):
    pages = [T.png(560, 520, i) for i in range(6)]
    return pages, reader.encode_pages(pages)


# ---- pooling / residual -------------------------------------------------------------------------------
def test_pool_bins_match_spec():
    for n in (16, 17, 23, 31, 44):
        assert pooling.bins(n) == [(i * n // 4, ((i + 1) * n + 3) // 4) for i in range(4)]
        h2, w2 = n, 19
        x = torch.randn(h2 * w2, 8)
        p = pooling.pool_k16(x, (1, 2 * h2, 2 * w2))
        g = x.T.reshape(8, h2, w2)
        for bi, (r0, r1) in enumerate(pooling.bins(h2)):
            for bj, (c0, c1) in enumerate(pooling.bins(w2)):
                assert torch.allclose(p[bi * 4 + bj], g[:, r0:r1, c0:c1].mean((1, 2)), atol=1e-5)


def test_residual_zero_init_and_full_r():
    m = ThumbResidual(d_in=64, d=32, heads=4, mlp=64)
    k16, nat = torch.randn(16, 64), torch.randn(50, 64)
    assert torch.equal(m(k16, nat), k16)
    assert torch.equal(m(nat, nat), nat)                       # full-R == teacher at init
    outs = m.pages([k16, k16[:16]], [nat, nat[:30]])
    assert all(torch.equal(o, k16) for o in outs)


def test_residual_param_count_real_size():
    n = ThumbResidual().n_params()
    assert n == 33_658_880          # 2 blocks; confirmed against the original module (paper text said ~29M: typo)


# ---- data / prompt ------------------------------------------------------------------------------------
def test_question_and_deck_qualification():
    q = D.Question("1", "q", "a", [1, 4])
    assert D.question_ok(q, 6) and not D.question_ok(q, 5) and not D.question_ok(D.Question("2", "q", "a", []), 6)
    assert D.merged_grid(520, 520) == (16, 16)
    assert not D.sizes_ok([[520, 400]] * 4)                    # 400 px -> 12 merged rows < 16
    assert D.sizes_ok([[520, 520]] * 4)


def test_dev_split_rule():
    decks = [f"d{i:03d}" for i in range(100)]
    dev, train = D.dev_split(decks)
    import random
    assert dev == random.Random(51).sample(sorted(decks), 60) and len(train) == 40 and not set(dev) & set(train)


def test_messages_layout():
    msgs = D.messages("Why?", 5, {0: "alpha", 2: "gamma", 4: "never shown"})
    texts = [c["text"] for m in msgs[2:-1] for c in m["content"] if c["type"] == "text"]
    assert texts == ["[page 1, its text:\nalpha]", "[page 2]", "[page 3, its text:\ngamma]", "[page 4]", "[page 5]"]
    assert msgs[0]["content"] == D.SYSTEM and msgs[1]["content"][0]["text"] == "Question: Why?"
    assert msgs[-1]["content"][0]["text"] == "Answer the question."


def test_page_texts_filter_and_cap():
    long = "x" * 5000
    ocr = {"d": {"1": [["low", [0, 0, 10, 10], 0.3], ["hi", [0, 0, 10, 10], 0.9]], "2": [], "3": [[long, [0, 20, 10, 30], 0.9]]}}
    t = D.page_texts(ocr, "d", 5)
    assert t[0] == "hi" and 1 not in t and len(t[2]) == D.OCR_MAX_CHARS and t[2].endswith("…")
    with pytest.raises(KeyError):
        D.page_texts({"d": {"1": []}}, "d", 5)


# ---- reader / conditions ------------------------------------------------------------------------------
def test_conditions_same_text_and_token_counts(reader, deck_pages):
    _, P = deck_pages
    res = ThumbResidual(d_in=P[0].feats.shape[1], d=32, heads=4, mlp=64)
    with torch.no_grad():
        for p in res.parameters():
            p.add_(0.01 * torch.randn_like(p))
    mem = C.deck_memories(P, {"k16r", "full-r"}, {"k16r": res, "full-r": res}, "cpu")
    texts = {0: "first page", 3: "fourth"}
    sigs, counts = set(), {}
    for name in ["full", "k16", "k16r", "bm25-1", "bm25-1+k16r", "full-r", "oracle-1+k16r"]:
        f, g, info = C.page_inputs(C.parse(name), P, mem, restore=2)
        inp = reader.build("What?", texts, f, g)
        sigs.add(reader.text_signature(inp))
        counts[name] = [x.shape[0] for x in f]
        assert len(image_spans(inp.input_ids[0], reader.image_token_id)) == 6
    assert len(sigs) == 1
    nat = P[0].feats.shape[0]
    assert counts["k16"] == [16] * 4 + [nat] * 2 and counts["full"] == [nat] * 6
    assert counts["bm25-1+k16r"] == [16, 16, nat, 16, nat, nat] and counts["full-r"] == [nat] * 6


def test_injected_features_reach_decoder(reader, deck_pages):
    _, P = deck_pages
    mem = C.deck_memories(P, set(), {}, "cpu")
    f, g, _ = C.page_inputs(C.parse("k16"), P, mem)
    a = reader.build("Q", {}, f, g)
    f2 = list(f)
    f2[0] = f2[0] + 1.0
    b = reader.build("Q", {}, f2, g)
    la, _ = reader.target_logits(a, "yes")
    lb, _ = reader.target_logits(b, "yes")
    assert not torch.allclose(la, lb)
    # changing DeepStack streams only also matters
    f3 = list(f)
    d = f3[0].shape[1] // 4
    f3[0] = f3[0].clone()
    f3[0][:, d:] += 1.0
    lc, _ = reader.target_logits(reader.build("Q", {}, f3, g), "yes")
    assert not torch.allclose(la, lc)


def test_generate_matches_teacher_forcing(reader, deck_pages):
    _, P = deck_pages
    mem = C.deck_memories(P, set(), {}, "cpu")
    f, g, _ = C.page_inputs(C.parse("k16"), P, mem)
    inp = reader.build("Q", {0: "abc"}, f, g)
    reader.tok.decode  # noqa: B018
    kw = reader._kw(inp.input_ids, inp.grid)
    from vagent.k16r.reader import inject
    with inject(reader.model, inp.feats), torch.no_grad():
        out = reader.model.generate(**kw, attention_mask=torch.ones_like(kw["input_ids"]), max_new_tokens=4,
                                    do_sample=False)
    new = out[0, inp.input_ids.shape[1]:]
    ids = torch.cat([inp.input_ids, new[None]], 1)
    with inject(reader.model, inp.feats), torch.no_grad():
        lg = reader.model(**reader._kw(ids, inp.grid), use_cache=False).logits[0]
    greedy = lg[inp.input_ids.shape[1] - 1: ids.shape[1] - 1].argmax(-1)
    assert torch.equal(greedy, new[:greedy.shape[0]])


def test_training_step_moves_residual(reader, deck_pages):
    import torch.nn.functional as F
    _, P = deck_pages
    res = ThumbResidual(d_in=P[0].feats.shape[1], d=32, heads=4, mlp=64)
    opt = torch.optim.AdamW(res.parameters(), lr=1e-2)
    k16 = {j: pooling.pool_k16(P[j].feats, P[j].grid) for j in range(4)}
    tf = [p.feats for p in P]
    t_in = reader.build("Q", {0: "t"}, tf, [p.grid for p in P])
    with torch.no_grad():
        tl, tgt = reader.target_logits(t_in, "blue")
    losses = []
    for _ in range(3):
        outs = res.pages([k16[j] for j in range(4)], [P[j].feats for j in range(4)])
        s_in = reader.build("Q", {0: "t"}, outs + [P[4].feats, P[5].feats], [pooling.K_GRID] * 4 + [P[4].grid, P[5].grid])
        sl, _ = reader.target_logits(s_in, "blue")
        loss = F.kl_div(torch.log_softmax(sl, -1), torch.log_softmax(tl, -1), log_target=True, reduction="batchmean") \
            + 0.25 * F.cross_entropy(sl, tgt)
        opt.zero_grad()
        loss.backward()
        assert res.out.weight.grad is not None and res.out.weight.grad.abs().sum() > 0
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0]


def test_selector_features_and_loss(reader, deck_pages):
    _, P = deck_pages
    mem = C.deck_memories(P, set(), {}, "cpu")
    f, g, _ = C.page_inputs(C.parse("k16"), P, mem)
    inp = reader.build("Q", {}, f, g)
    layers = S.layer_ids(reader.n_layers())
    assert S.layer_ids(36) == [17, 26]
    pf = S.page_features(reader.hidden(inp, layers), inp.spans, [0, 1, 2, 3], inp.input_ids[0], reader.vision_end_id)
    assert pf.shape == (4, 4 * reader.model.config.text_config.hidden_size) and pf.dtype == torch.float16
    probe = S.Probe(d_in=pf.shape[1])
    sc = probe(pf, S.scalars([1.0, 0.5, 0.0, 0.2], 4))
    loss = S.listwise_loss(sc, [1, 2])
    assert torch.isclose(loss, -torch.log(torch.softmax(sc, -1)[[1, 2]].sum()))
    assert S.top1(torch.tensor([0.5, 2.0, 2.0, 1.0])) == 1


# ---- bm25 / metrics -----------------------------------------------------------------------------------
def test_bm25():
    docs = ["the revenue grew in 2019", "", "Revenue revenue table", "unrelated words here"]
    s = bm25.scores("Revenue in 2019?", docs)
    assert s[1] == 0 and s[3] == 0 and s[0] > 0 and s[2] > 0
    n, df = 4, 2
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    assert idf > 0
    assert bm25.top1([1.0, 3.0, 3.0]) == 1 and bm25.normalized([0, 0]) == [0, 0] and bm25.normalized([2, 4]) == [0.5, 1]
    assert bm25.scores("x", ["", ""]) == [0.0, 0.0]


def test_em_f1_and_bootstrap():
    assert M.em_f1("The Apple.", "apple") == (1.0, 1.0)
    assert M.em_f1("red apple", "apple")[1] == pytest.approx(2 / 3)
    assert M.ldu_em("a, b", ["a", "b"]) == 1.0
    assert M.ldu_score("", "x", "String") == 0.0
    d = [1.0] * 10 + [0.0] * 10
    m, lo, hi = M.paired_bootstrap(d, [f"c{i % 5}" for i in range(20)])
    assert m == 0.5 and lo <= m <= hi
    m, lo, hi = M.paired_bootstrap([1.0] * 6, list("aabbcc"))
    assert (m, lo, hi) == (1.0, 1.0, 1.0)


def test_parse_conditions():
    assert C.parse("colqwen-1+k16r") == C.Condition("colqwen-1+k16r", "colqwen", "k16r")
    assert C.parse("learned-1") == C.Condition("learned-1", "learned", "k16")
    assert C.parse("k16r-kl") == C.Condition("k16r-kl", None, "k16r-kl")
    assert C.parse("full-r").mem == "full-r" and C.parse("full").mem == "native"
    with pytest.raises(ValueError):
        C.parse("foo-1+k16r")


# ---- end to end (scripts) -----------------------------------------------------------------------------
def _parquet(path: Path, decks: dict):
    import pyarrow as pa
    import pyarrow.parquet as pq
    n = max(len(d["pages"]) for d in decks.values())
    cols = {"deck_name": [], "qa_id": [], "question": [], "answer": [], "evidence_pages": []}
    cols.update({f"page_{i}": [] for i in range(1, n + 1)})
    k = 0
    for name, d in decks.items():
        for q in d["qs"]:
            cols["deck_name"].append(name)
            cols["qa_id"].append(k)
            k += 1
            cols["question"].append(q[0])
            cols["answer"].append(q[1])
            cols["evidence_pages"].append(q[2])
            for i in range(n):
                cols[f"page_{i + 1}"].append({"bytes": d["pages"][i], "path": None} if i < len(d["pages"]) else None)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), str(path), row_group_size=8)


def _run(*args):
    r = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_end_to_end(tmp_path):
    root = tmp_path / "SlideVQA"
    page = {i: T.png(520, 520, i) for i in range(8)}
    small = T.png(520, 300, 99)

    def mk(prefix, n):
        decks = {}
        for i in range(n):
            pg = [page[(i + j) % 8] for j in range(5)]
            decks[f"{prefix}{i:03d}"] = {"pages": pg, "qs": [(f"what is on page {1 + i % 3}?", "red", [1 + i % 3]),
                                                             ("last page?", "blue", [5])]}       # second fails the rule
        return decks
    train = mk("tr", 62)
    train["tr_bad"] = {"pages": [small] * 5, "qs": [("q", "a", [1])]}
    _parquet(root / "data/train-00000-of-00001.parquet", train)
    _parquet(root / "data/test-00000-of-00001.parquet", mk("te", 3))
    _parquet(root / "data/val-00000-of-00001.parquet", mk("va", 2))
    ocr = {"pages": {d: {str(j): [[f"text {d} {j}", [0, 0, 50, 10], 0.9]] for j in range(1, 6)}
                     for d in list(train) + list(mk("te", 3)) + list(mk("va", 2))}}
    ocr_path = tmp_path / "ocr.json"
    ocr_path.write_text(json.dumps(ocr))
    data = tmp_path / "k16r"
    splits = tmp_path / "splits.json"
    _run("experiments/compact_restore/prep_slidevqa.py", "--root", str(root), "--out-dir", str(data), "--splits-out", str(splits))
    sp = json.load(open(splits))
    assert len(sp["dev"]["decks"]) == 60 and len(sp["train"]["decks"]) == 2 and "tr_bad" not in sp["train"]["decks"]
    assert len(sp["test"]["qa_ids"]) == 3                     # "last page?" questions removed
    common = ["--model", "tiny:4", "--device", "cpu"]
    for name, extra in (("k16r", []), ("k16r-kl", ["--ce-weight", "0"]), ("full-r", ["--mode", "full-r"]),
                        ("k16r-o", ["--teacher", "oracle", "--ce-weight", "0"])):
        _run("experiments/compact_restore/train_k16r.py", "--name", name, "--index", str(data / "slidevqa_train_index.json"),
             "--root", str(root), "--splits", str(splits), "--ocr", str(ocr_path), "--out", str(tmp_path / name),
             "--steps", "2", "--d", "32", "--heads", "4", "--mlp", "64", *common, *extra)
        run = json.load(open(tmp_path / name / "run.json"))
        assert run["steps_done"] == 2 and len(run["sha256"]) == 64
    log = [json.loads(l) for l in open(tmp_path / "k16r" / "log.jsonl")]
    assert [r["step"] for r in log] == [0, 1] and all(r["n_q"] == 1 for r in log)
    fr = [json.loads(l) for l in open(tmp_path / "full-r" / "log.jsonl")]
    assert fr[0]["kl"] == pytest.approx(0.0, abs=1e-5)      # full-R starts equal to the teacher
    _run("experiments/compact_restore/selector_features.py", "--part", "train+dev", "--index", str(data / "slidevqa_train_index.json"),
         "--root", str(root), "--splits", str(splits), "--ocr", str(ocr_path), "--out", str(tmp_path / "sel"),
         "--max-decks", "6", *common)
    # dev.pt has 6 decks (dev first); make a tiny train.pt from it for the trainer smoke test
    rows = torch.load(tmp_path / "sel" / "dev.pt", weights_only=False)
    torch.save(rows, tmp_path / "sel" / "train.pt")
    _run("experiments/compact_restore/train_selector.py", "--feats", str(tmp_path / "sel"), "--out", str(tmp_path / "learned1"),
         "--epochs", "3")
    _run("experiments/compact_restore/selector_features.py", "--part", "test", "--index", str(data / "slidevqa_test_index.json"),
         "--root", str(root), "--ocr", str(ocr_path), "--out", str(tmp_path / "sel_test"), *common)
    _run("experiments/compact_restore/train_selector.py", "--choose", str(tmp_path / "learned1" / "probe.pt"),
         "--feats-file", str(tmp_path / "sel_test" / "test.pt"), "--choices-out", str(tmp_path / "learned_test.json"))
    colq = {"choices": {q: 0 for q in sp["test"]["qa_ids"]}}
    (tmp_path / "colqwen_test.json").write_text(json.dumps(colq))
    conds = "full,k16,k16r,bm25-1,learned-1,colqwen-1,oracle-1,learned-1+k16r,colqwen-1+k16r,k16r-kl,learned-1+k16r-kl,learned-1+k16r-o,full-r"
    _run("experiments/compact_restore/evaluate.py", "--index", str(data / "slidevqa_test_index.json"), "--root", str(root),
         "--ocr", str(ocr_path), "--conditions", conds, "--residual", f"k16r={tmp_path / 'k16r' / 'k16r.pt'}",
         f"k16r-kl={tmp_path / 'k16r-kl' / 'k16r.pt'}", f"k16r-o={tmp_path / 'k16r-o' / 'k16r.pt'}",
         f"full-r={tmp_path / 'full-r' / 'k16r.pt'}", "--choices", f"learned={tmp_path / 'learned_test.json'}",
         f"colqwen={tmp_path / 'colqwen_test.json'}", "--out", str(tmp_path / "eval"), "--max-new-tokens", "4",
         "--offload", *common)
    rows = [json.loads(l) for l in open(tmp_path / "eval" / "rows.jsonl")]
    assert len(rows) == 3 * len(conds.split(","))
    assert len({r["text_sig"] for r in rows if r["qa_id"] == rows[0]["qa_id"]}) == 1
    # resume: nothing new
    _run("experiments/compact_restore/evaluate.py", "--index", str(data / "slidevqa_test_index.json"), "--root", str(root),
         "--ocr", str(ocr_path), "--conditions", "full,k16", "--out", str(tmp_path / "eval"), "--max-new-tokens", "4",
         *common)
    assert len([json.loads(l) for l in open(tmp_path / "eval" / "rows.jsonl")]) == len(rows)
    _run("experiments/compact_restore/analyze.py", "--svqa", str(tmp_path / "eval" / "rows.jsonl"), "--out", str(tmp_path / "an"))
    s = json.load(open(tmp_path / "an" / "summary.json"))
    assert set(s["checks"]) >= {"R1", "R2", "R3", "R4"} and "k16r - k16" in s["svqa"]["contrasts"]


def test_ldu_end_to_end(tmp_path):
    import pymupdf
    root = tmp_path / "LongDocURL"
    (root / "documents").mkdir(parents=True)
    for doc in ("4001", "4002"):
        d = pymupdf.open()
        for p in range(40):
            page = d.new_page(width=595, height=842)
            page.insert_text((72, 72 + 10 * (p % 30)), f"doc {doc} page {p + 1} revenue {p * 7}", fontsize=14)
        d.save(str(root / "documents" / f"{doc}.pdf"))
    rows = [
        {"question_id": "q1", "doc_no": "4001", "question": "revenue on page 3?", "answer": 14, "answer_format": "Integer",
         "evidence_pages": [3], "evidence_sources": ["Table"], "start_end_idx": [1, 30]},
        {"question_id": "q2", "doc_no": "4001", "question": "list?", "answer": ["a", "b"], "answer_format": "List",
         "evidence_pages": [5, 6], "evidence_sources": ["Figure", "Text"], "start_end_idx": [1, 30]},
        {"question_id": "q3", "doc_no": "4001", "question": "text only", "answer": "x", "answer_format": "String",
         "evidence_pages": [5], "evidence_sources": ["Pure-text (Plain-text)"], "start_end_idx": [1, 30]},
        {"question_id": "q4", "doc_no": "4002", "question": "late evidence", "answer": "y", "answer_format": "String",
         "evidence_pages": [40], "evidence_sources": ["Table"], "start_end_idx": [11, 40]},
        {"question_id": "q5", "doc_no": "4002", "question": "unanswerable", "answer": "Not answerable",
         "answer_format": "String", "evidence_pages": [12], "evidence_sources": ["Table"], "start_end_idx": [11, 40]},
        {"question_id": "q6", "doc_no": "4002", "question": "ok", "answer": 1.5, "answer_format": "Float",
         "evidence_pages": [12], "evidence_sources": ["Layout", "Table"], "start_end_idx": [11, 40]},
    ]
    (root / "LongDocURL_public_with_subtask_category.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    data, splits = tmp_path / "k16r", tmp_path / "ldu_splits.json"
    out = _run("experiments/compact_restore/prep_ldu.py", "--root", str(root), "--out-dir", str(data), "--splits-out", str(splits))
    sp = json.load(open(splits))
    assert sp["ldu_ft"]["qa_ids"] == ["q1", "q2", "q6"] and sp["ldu_ft"]["decks"] == ["4001@1", "4002@11"], out
    idx = json.load(open(data / "ldu_ft_index.json"))["decks"]
    assert [q["evidence"] for q in idx["4002@11"]["questions"]] == [[2]] and len(idx["4001@1"]["sizes"]) == 30
    store = D.DeckStore(data / "ldu_ft_index.json", root=data)
    deck = store.get("4002@11")
    assert deck.n == 30 and deck.cluster == "4002" and deck.questions[0].extra["answer_raw"] == 1.5
    ocr = {"pages": {d: {str(j): [[f"p{j}", [0, 0, 10, 10], 0.9]] for j in range(1, 31)} for d in ("4001@1", "4002@11")}}
    (tmp_path / "ocr.json").write_text(json.dumps(ocr))
    _run("experiments/compact_restore/evaluate.py", "--data", "ldu", "--index", str(data / "ldu_ft_index.json"), "--root", str(data),
         "--ocr", str(tmp_path / "ocr.json"), "--conditions", "full,k16,oracle-1,bm25-1", "--out", str(tmp_path / "ev"),
         "--max-new-tokens", "3", "--model", "tiny:4", "--device", "cpu")
    rows = [json.loads(l) for l in open(tmp_path / "ev" / "rows.jsonl")]
    assert len(rows) == 12 and all("score" in r and "em" in r for r in rows)
    assert all(r["restored_is_gold"] for r in rows if r["cond"] == "oracle-1")
    _run("experiments/compact_restore/analyze.py", "--ldu", str(tmp_path / "ev" / "rows.jsonl"), "--out", str(tmp_path / "an"))


def test_vllm_client_requests_and_summary(tmp_path):
    """measure_vllm with a fake server: request layout (raw images for full, embeds otherwise), usage bookkeeping,
    KV polling and the ratio summary."""
    import argparse
    import types

    from experiments.compact_restore import measure_vllm as MV
    from vagent.k16r import serving as V
    from vagent.trace.transport import b64_tensor
    pages = [T.png(520, 520, i) for i in range(5)]
    deck = D.Deck("dk", pages, [D.Question("q1", "what?", "red", [2])], "dk")
    store = types.SimpleNamespace(get=lambda n: deck)
    ocr = {"dk": {str(j): [[f"t{j}", [0, 0, 5, 5], 0.9]] for j in range(1, 6)}}
    tower = V.VisionTower("tiny:4", "cpu")
    seen = []

    def post(url, body):
        parts = [c for m in body["messages"] if isinstance(m["content"], list) for c in m["content"] if c["type"] != "text"]
        seen.append([p["type"] for p in parts])
        n_tok = 0
        for p in parts:
            if p["type"] == "image_embeds":
                g = b64_tensor(p["image_embeds"]["image_grid_thw"]).tolist()
                feats = b64_tensor(p["image_embeds"]["image_embeds"])
                assert feats.shape[0] == g[0] * g[1] * g[2] // 4
                n_tok += feats.shape[0]
            else:
                n_tok += 256
        return {"choices": [{"message": {"content": "red"}}],
                "usage": {"prompt_tokens": n_tok + 50, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 10}}}

    usage = iter([0.1, 0.3, 0.2] * 100)
    poller = V.KVPoller("http://x", get=lambda url: f"vllm:kv_cache_usage_perc {next(usage)}\n")
    a = argparse.Namespace(url="http://x", served_model="m", max_tokens=8, data="slidevqa")
    rows_path = tmp_path / "rows.jsonl"
    for name in ("full", "k16", "oracle-1"):
        MV.run_condition(C.parse(name), ["dk"], store, ocr, tower, {}, {}, {}, a, rows_path, poller, 1000, post=post)
    assert seen[0] == ["image_url"] * 5 and seen[1] == ["image_embeds"] * 5
    rows = [json.loads(l) for l in open(rows_path)]
    assert [r["cond"] for r in rows] == ["full", "k16", "oracle-1"] and rows[2]["restored"] == 1
    assert all(r["uncached_tokens"] == r["prompt_tokens"] - 10 and r["kv_peak_tokens"] >= 100 for r in rows)
    assert rows[1]["prompt_tokens"] < rows[2]["prompt_tokens"]          # restoring a page adds its native tokens
    s = MV.summarize(rows, ["full", "k16", "oracle-1"])["conditions"]
    assert s["full"]["u_ratio"] == 1 and s["k16"]["u_ratio"] < 1 and s["k16"]["quality"] == 100.0
