"""Step 3 (v13): train k16R and its ablations (docs/compact-visual-memory-method.md §4, §6 "Ablations"; paper Eq. 9).

    teacher  frozen reader, no_grad; retired pages = OCR text + native features ("full"), or with --teacher oracle:
             gold-evidence retired pages native, other retired pages k16, last two pages native
    student  retired pages = OCR text + k16R (all retired pages compressed, nothing restored); --mode full-r:
             retired pages = full-R(native) (queries and keys are the page's native tokens; equals the teacher at init)
    The text and the target are identical between teacher and student (checked by sha256 of the page texts).
    target   gold answer + <|im_end|> after the generation prompt (teacher forcing), fp32 logits at the target positions
    loss     F.kl_div(log_softmax(s), log_softmax(t), log_target=True, reduction="batchmean")  (mean over target tokens)
             + ce_weight * CE(s, gold)
    batch    one deck per step; every question of the deck back-propagates L / n_q
    order    train decks sorted, shuffled with random.Random(51), each deck at most once
    optim    AdamW lr 2e-4, wd 0, grad clip 1.0, seed 51;
             LambdaLR: min(1, (s+1)/30) * 0.5 * (1 + cos(pi * min(s, P) / P)), P = 1002
    stop     a FIXED number of steps: 791 (the original run hit a 15,000 s wall clock at 791 / 1,002 steps); P stays
             1002 so the learning-rate schedule matches. Ablations use the same recipe, order and 791 steps.
    reader   train() mode with gradient checkpointing (use_reentrant=False); its weights are frozen.

Runs (outputs <out>/k16r.pt with sha256, log.jsonl, run.json):
    main      --name k16r                      (KL(full) + 0.25 CE)
    -KL       --name k16r-kl  --ce-weight 0     (KL(full) only)
    -O        --name k16r-o   --teacher oracle --ce-weight 0
    -OC       --name k16r-oc  --teacher oracle            (dev only in the paper)
    full-R    --name full-r   --mode full-r
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compact_restore.common import deck_order, env_info, git_rev, jsonl_append, load_reader  # noqa: E402


def lr_lambda(P: int, warmup: int = 30):
    def f(s: int) -> float:
        return min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, P) / P))
    return f


def teacher_feats(kind: str, pages, k16: dict, gold_retired: list[int]):
    from vagent.k16r.pooling import K_GRID
    n = len(pages)
    feats, grids = [], []
    for j in range(n):
        if j >= n - 2 or kind == "full" or j in gold_retired:
            feats.append(pages[j].feats)
            grids.append(pages[j].grid)
        else:
            feats.append(k16[j])
            grids.append(K_GRID)
    return feats, grids


def student_feats(mode: str, module, pages, k16: dict):
    """Per-page features with gradients into `module` (k16R or full-R), window pages native."""
    from vagent.k16r.pooling import K_GRID
    n = len(pages)
    retired = list(range(n - 2))
    if mode == "residual":
        outs = module.pages([k16[j] for j in retired], [pages[j].feats for j in retired])
        grids = [K_GRID] * len(retired)
    else:
        nat = [pages[j].feats for j in retired]
        outs = module.pages(nat, nat)
        grids = [pages[j].grid for j in retired]
    feats = list(outs) + [pages[j].feats for j in range(n - 2, n)]
    return feats, grids + [pages[j].grid for j in range(n - 2, n)]


def train(reader, decks, store, ocr, a, log_path, device):
    import torch
    import torch.nn.functional as F

    from vagent.k16r import data as D
    from vagent.k16r.pooling import pool_k16
    from vagent.k16r.residual import ThumbResidual
    torch.manual_seed(a.seed)
    D_in = None
    module = opt = sched = None
    step = 0
    for name in decks:
        if step >= a.steps:
            break
        t0 = time.time()
        deck = store.get(name)
        with torch.no_grad():
            pages = reader.encode_pages(deck.pages)
        if module is None:
            D_in = pages[0].feats.shape[-1]
            module = ThumbResidual(d_in=D_in, d=a.d, layers=a.layers, heads=a.heads, mlp=a.mlp).to(device)
            opt = torch.optim.AdamW(module.parameters(), lr=a.lr, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(a.P, a.warmup))
            print(f"ThumbResidual: {module.n_params():,} parameters (original: 33,658,880)", flush=True)
        retired = deck.retired
        with torch.no_grad():
            k16 = {j: pool_k16(pages[j].feats, pages[j].grid) for j in retired}
        texts = D.page_texts(ocr, deck.name, deck.n)
        module.train()
        reader.model.train()
        opt.zero_grad(set_to_none=True)
        qs = deck.questions
        tot = {"loss": 0.0, "kl": 0.0, "ce": 0.0, "n_t": 0}
        for q in qs:
            gold = [p - 1 for p in q.evidence]
            tf, tg = teacher_feats(a.teacher, pages, k16, gold)
            t_in = reader.build(q.question, texts, tf, tg)
            with torch.no_grad():
                t_logits, tgt = reader.target_logits(t_in, q.answer)
            sf, sg = student_feats(a.mode, module, pages, k16)
            s_in = reader.build(q.question, texts, sf, sg)
            assert reader.text_signature(s_in) == reader.text_signature(t_in), "teacher / student text differ"
            s_logits, tgt2 = reader.target_logits(s_in, q.answer)
            assert torch.equal(tgt, tgt2)
            kl = F.kl_div(torch.log_softmax(s_logits, -1), torch.log_softmax(t_logits, -1), log_target=True,
                          reduction="batchmean")
            ce = F.cross_entropy(s_logits, tgt)
            loss = kl + a.ce_weight * ce
            (loss / len(qs)).backward()
            tot["loss"] += float(loss) / len(qs)
            tot["kl"] += float(kl) / len(qs)
            tot["ce"] += float(ce) / len(qs)
            tot["n_t"] += int(tgt.numel())
        gn = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        opt.step()
        sched.step()
        reader.model.eval()
        row = {"step": step, "deck": name, "n_q": len(qs), **{k: round(v, 5) for k, v in tot.items() if k != "n_t"},
               "n_target_tokens": tot["n_t"], "grad_norm": round(float(gn), 4), "lr": sched.get_last_lr()[0],
               "s": round(time.time() - t0, 2)}
        if torch.cuda.is_available():
            row["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        jsonl_append(log_path, row)
        if step % 10 == 0:
            print(json.dumps(row), flush=True)
        step += 1
    return module, step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="k16r")
    ap.add_argument("--index", default="data/k16r/slidevqa_train_index.json")
    ap.add_argument("--root", default="data/SlideVQA")
    ap.add_argument("--splits", default="configs/splits/slidevqa_k16r.json")
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["residual", "full-r"], default="residual")
    ap.add_argument("--teacher", choices=["full", "oracle"], default="full")
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=791)
    ap.add_argument("--P", type=int, default=1002)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--mlp", type=int, default=2048)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.mode == "full-r" and a.teacher != "full":
        raise SystemExit("full-R uses the full teacher")
    import torch

    from vagent.k16r import data as D
    from vagent.k16r.residual import file_sha256, save
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "k16r.pt").exists():
        raise SystemExit(f"{out}/k16r.pt exists; use a new --out")
    splits = json.load(open(a.splits))
    train_decks = deck_order(splits["train"]["decks"], a.seed)
    if len(train_decks) < a.steps:
        print(f"warning: {len(train_decks)} train decks < {a.steps} steps; one pass only", flush=True)
    store = D.DeckStore(a.index, root=a.root)
    ocr = D.load_ocr(a.ocr)
    reader, _ = load_reader(a.model, a.device, grad_ckpt=True)
    run = {"args": vars(a), "env": env_info(), "git": git_rev(), "n_train_decks": len(train_decks),
           "first_decks": train_decks[:5]}
    json.dump(run, open(out / "run.json", "w"), indent=1)
    t0 = time.time()
    module, steps = train(reader, train_decks, store, ocr, a, out / "log.jsonl", a.device)
    save(module.cpu(), out / "k16r.pt", {"name": a.name, "steps": steps, "args": vars(a)})
    run.update(steps_done=steps, train_s=round(time.time() - t0, 1), n_params=module.n_params(),
               sha256=file_sha256(out / "k16r.pt"))
    if torch.cuda.is_available():
        run["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    json.dump(run, open(out / "run.json", "w"), indent=1)
    print(json.dumps({k: run[k] for k in ("steps_done", "train_s", "n_params", "sha256")}))


if __name__ == "__main__":
    main()
