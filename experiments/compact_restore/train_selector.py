"""Step 4b (v13): train the learned-1 probe and write its top-1 choices (docs/compact-visual-memory-method.md §5.1).

    probe   LN -> Linear(16384, 256) -> GELU -> Dropout 0.1 -> Linear(256, 1) + linear term of the 2 scalars
    loss    -log sum_{gold retired pages} softmax(scores), averaged over the batch
    optim   AdamW lr 1e-3, wd 0.01, batch 32 questions, 40 epochs; torch.manual_seed(52); each epoch shuffles the
            training questions with random.Random(52) (one generator for the whole run)
    select  the epoch with the best dev hit@1 (ties -> earlier epoch; the original run chose epoch 25, dev hit@1 0.927,
            BM25 0.778)

    python experiments/compact_restore/train_selector.py --feats runs/v13/selector_feats --out runs/v13/learned1
    python experiments/compact_restore/train_selector.py --choose runs/v13/learned1/probe.pt --feats-file runs/v13/sel_test/test.pt \
        --choices-out runs/v13/choices/learned_test.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.compact_restore.common import env_info  # noqa: E402


def hit1(probe, rows, device) -> float:
    import torch

    from vagent.k16r import selector as S
    probe.eval()
    ok = 0
    with torch.no_grad():
        for r in rows:
            s = probe(r["feats"].to(device), r["scalars"].to(device))
            ok += S.top1(s) in r["gold"]
    return ok / max(len(rows), 1)


def train(a):
    import torch

    from vagent.k16r import selector as S
    from vagent.k16r.residual import file_sha256
    feats = Path(a.feats)
    dev = torch.load(feats / "dev.pt", weights_only=False)
    tr = torch.load(feats / "train.pt", weights_only=False)
    tr = [r for r in tr if r["gold"]]
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    probe = S.Probe(d_in=int(tr[0]["feats"].shape[1])).to(a.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=a.lr, weight_decay=a.wd)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bm25_dev = sum(r["bm25_top1"] in r["gold"] for r in dev) / max(len(dev), 1)
    best, log = None, []
    for ep in range(1, a.epochs + 1):
        probe.train()
        order = list(range(len(tr)))
        rng.shuffle(order)
        tot = 0.0
        for s in range(0, len(order), a.batch):
            opt.zero_grad(set_to_none=True)
            batch = [tr[i] for i in order[s:s + a.batch]]
            loss = sum(S.listwise_loss(probe(r["feats"].to(a.device), r["scalars"].to(a.device)), r["gold"])
                       for r in batch) / len(batch)
            loss.backward()
            opt.step()
            tot += float(loss) * len(batch)
        h = hit1(probe, dev, a.device)
        log.append({"epoch": ep, "train_loss": tot / len(tr), "dev_hit1": h})
        print(json.dumps(log[-1]), flush=True)
        if best is None or h > best[1]:
            best = (ep, h)
            S.save(probe.cpu(), out / "probe.pt", {"epoch": ep, "dev_hit1": h})
            probe.to(a.device)
    info = {"env": env_info(), "args": vars(a), "best_epoch": best[0], "dev_hit1": best[1], "dev_bm25_hit1": bm25_dev,
            "n_train": len(tr), "n_dev": len(dev), "sha256": file_sha256(out / "probe.pt"), "log": log,
            "original": {"best_epoch": 25, "dev_hit1": 0.927, "dev_bm25_hit1": 0.778}}
    json.dump(info, open(out / "selector.json", "w"), indent=1)
    print(json.dumps({k: info[k] for k in ("best_epoch", "dev_hit1", "dev_bm25_hit1", "sha256")}))


def choose(a):
    import torch

    from vagent.k16r import selector as S
    probe = S.load(a.choose, a.device)
    rows = torch.load(a.feats_file, weights_only=False)
    out = {}
    with torch.no_grad():
        for r in rows:
            out[r["qa_id"]] = S.top1(probe(r["feats"].to(a.device), r["scalars"].to(a.device)))
    Path(a.choices_out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"selector": "learned", "probe": a.choose, "choices": out}, open(a.choices_out, "w"))
    print(f"{len(out)} choices -> {a.choices_out}; hit@1 {sum(out[r['qa_id']] in r['gold'] for r in rows) / len(rows):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", help="directory with dev.pt and train.pt")
    ap.add_argument("--out")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=52)
    ap.add_argument("--choose", help="probe.pt: write top-1 choices for --feats-file")
    ap.add_argument("--feats-file")
    ap.add_argument("--choices-out")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    choose(a) if a.choose else train(a)


if __name__ == "__main__":
    main()
