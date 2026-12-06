"""Held-out confirmation sampling: subset.exclude_clusters_of drops every cluster used in given runs."""
from __future__ import annotations

import json


def test_exclude_clusters_of_runs(mmlb_data, tmp_path):
    from vagent.datasets import get_adapter
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    ad = get_adapter(ds, {})
    every = ad.load({})
    assert {ad.cluster_of(s) for s in every} == {"docA.pdf", "docB.pdf"}
    run = tmp_path / "runs" / "dev"
    (run / "episodes").mkdir(parents=True)
    json.dump({"sample_id": "0000"}, open(run / "episodes" / "e.json", "w"))   # sample 0000 is on docA.pdf
    held_out = ad.load({"exclude_clusters_of": [str(run)]})
    # every docA question goes, not just sample 0000: its sibling question on docA is correlated with it
    assert held_out and {ad.cluster_of(s) for s in held_out} == {"docB.pdf"}


def test_split_file_parts(mmlb_data, tmp_path):
    import importlib.util
    from pathlib import Path
    from vagent.datasets import get_adapter
    spec = importlib.util.spec_from_file_location("make_splits", Path(__file__).parents[1] / "experiments/make_splits.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    ad = get_adapter(ds, {})
    ms.DEV = {"shuffle": True, "seed": 0, "limit": 1}
    s = ms.split(ad)
    assert s["parts"]["dev"] == [x.id for x in ad.load(ms.DEV)]
    dev_c = {ad.cluster_of(x) for x in ad.load({"ids": s["parts"]["dev"]})}
    test = ad.load({"ids": s["parts"]["test"]})
    assert test and not dev_c & {ad.cluster_of(x) for x in test}
    f = tmp_path / "split.json"
    json.dump(s, open(f, "w"))
    assert [x.id for x in ad.load({"split": str(f), "part": "test"})] == s["parts"]["test"]
