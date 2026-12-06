"""Fixed dev / test / train splits per dataset (2026-10-22), written to configs/splits/<dataset>.json.

dev   = the 200 tuning items every dev run uses (subset shuffle=true, seed=0, limit=200), kept exactly as is.
test  = held-out items whose clusters (AndroTMem base task with its _01/_02 variants, document, document set)
        share nothing with dev; run once, after the method is fixed.
train = AndroTMem only: the remaining clusters, for GUI training. Documents train on SlideVQA, so every
        non-dev document item is test.

The non-dev AndroTMem clusters are shuffled (seed 1) and split 1:2 into test:train by cluster.
Use in a run config: --set subset.split=configs/splits/<dataset>.json --set subset.part=test

v8 (2026-10-26, paper-draft protocol: predictor training / calibration / development / confirmation separated
by base task or document): two more parts, carved by cluster with seed 2 and WITHOUT touching dev or test ids
  pred_train = where the signed-loss predictor's replacement labels are generated and the head is trained
  calib      = held-out states for predictor calibration, cost-model fits and lambda_0 / delta selection
AndroTMem: pred_train = 3/4 of the train clusters, calib = the other 1/4 (train itself is unchanged: vision-LoRA
training data). Documents: there is no train part, so the test clusters are split 1/2 : 1/6 : 1/3 into
test (confirmation, unchanged ids list shrinks) : calib : pred_train. The previous test list is kept as
`test_v1` for the record. Rerunning this script is deterministic.

  python experiments/make_splits.py configs/runs/{mmlb_doc_dev,longdocurl_full,xldocbench_full,androtmem_agent_dev}.yaml
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from vagent.config import load_run_config
from vagent.datasets import get_adapter

DEV = {"shuffle": True, "seed": 0, "limit": 200}
TEST_SHARE = 1 / 3


def split(adapter) -> dict:
    every = adapter.load_all()
    dev = adapter.load(DEV)
    dev_c = {adapter.cluster_of(s) for s in dev}
    rest = [s for s in every if adapter.cluster_of(s) not in dev_c]
    parts = {"dev": [s.id for s in dev]}
    if adapter.kind == "app":
        clusters = sorted({adapter.cluster_of(s) for s in rest})
        random.Random(1).shuffle(clusters)
        test_c = set(clusters[:round(len(clusters) * TEST_SHARE)])
        parts["test"] = [s.id for s in rest if adapter.cluster_of(s) in test_c]
        parts["train"] = [s.id for s in rest if adapter.cluster_of(s) not in test_c]
    else:
        parts["test"] = [s.id for s in rest]
    parts.update(_v8_parts(adapter, every, parts))
    clusters_of = {k: len({adapter.cluster_of(s) for s in every if s.id in set(v)}) for k, v in parts.items()}
    return {"dataset": adapter.name, "dev_subset": DEV, "test_share": TEST_SHARE if adapter.kind == "app" else None,
            "n_items": {k: len(v) for k, v in parts.items()}, "n_clusters": clusters_of,
            "n_dev_cluster_items_excluded": len(every) - len(dev) - len(rest), "parts": parts}


def _v8_parts(adapter, every, parts) -> dict:
    """pred_train / calib (see module docstring). Deterministic (seed 2) given the existing parts."""
    by_id = {s.id: s for s in every}
    out = {}
    if adapter.kind == "app":
        clusters = sorted({adapter.cluster_of(by_id[i]) for i in parts["train"]})
        random.Random(2).shuffle(clusters)
        calib_c = set(clusters[:round(len(clusters) / 4)])
        out["calib"] = [i for i in parts["train"] if adapter.cluster_of(by_id[i]) in calib_c]
        out["pred_train"] = [i for i in parts["train"] if adapter.cluster_of(by_id[i]) not in calib_c]
    else:
        clusters = sorted({adapter.cluster_of(by_id[i]) for i in parts["test"]})
        random.Random(2).shuffle(clusters)
        n = len(clusters)
        pred_c, calib_c = set(clusters[:round(n / 3)]), set(clusters[round(n / 3):round(n / 3) + round(n / 6)])
        out["test_v1"] = list(parts["test"])
        out["pred_train"] = [i for i in parts["test"] if adapter.cluster_of(by_id[i]) in pred_c]
        out["calib"] = [i for i in parts["test"] if adapter.cluster_of(by_id[i]) in calib_c]
        parts["test"] = [i for i in parts["test"] if adapter.cluster_of(by_id[i]) not in pred_c | calib_c]
    return out


def main(paths):
    out_dir = Path(__file__).resolve().parents[1] / "configs" / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in paths:
        cfg = load_run_config(p)
        s = split(get_adapter(cfg["dataset"], cfg))
        json.dump(s, open(out_dir / f"{s['dataset']}.json", "w"), indent=1)
        print(s["dataset"], s["n_items"], s["n_clusters"], "excluded:", s["n_dev_cluster_items_excluded"])


if __name__ == "__main__":
    main(sys.argv[1:])
