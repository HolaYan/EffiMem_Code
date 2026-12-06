"""vagent.profiling.compare on synthetic run dirs (no model, no dataset files)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from vagent.profiling.compare import accuracy_ci, compare, paired_diff, verdict, write_outputs


def make_androtmem_run(root, name, scores_by_task, gold_types=None, mem_per_call=1000.0, policy="noop"):
    """scores_by_task: {task_id: [step scores]}; task ids 'U<k>__code' share a cluster per UUID."""
    d = root / name
    (d / "episodes").mkdir(parents=True)
    json.dump({"run": {"policy": policy}, "dataset": {"name": "androtmem"}}, open(d / "manifest.json", "w"))
    json.dump({"dataset": "androtmem", "metrics": {}}, open(d / "scores.json", "w"))
    rows = []
    for tid, ss in scores_by_task.items():
        ep = {"episode_id": f"androtmem__{tid}", "sample_id": tid, "dataset": "androtmem", "policy": policy,
              "extra": {"task_id": tid}, "step_scores": {f"s{i}": v for i, v in enumerate(ss)}}
        json.dump(ep, open(d / "episodes" / f"{tid}.json", "w"))
        for i in range(len(ss)):
            rows.append({"usage_id": "agent", "episode_id": ep["episode_id"], "prompt_tokens": 2 * mem_per_call,
                         "computed_prompt_tokens": mem_per_call, "seg_tokens.hist_image": mem_per_call})
    pd.DataFrame(rows).to_parquet(d / "calls.parquet")
    if gold_types is not None:
        json.dump(gold_types, open(d / "gold_step_types.json", "w"))
    return d


def make_doc_run(root, name, scores, dataset="slidevqa", policy="noop"):
    d = root / name
    (d / "episodes").mkdir(parents=True)
    # dataset files deliberately absent -> one cluster per question, with a note
    json.dump({"run": {"policy": policy}, "dataset": {"name": dataset, "annotations": str(root / "nope.jsonl")}},
              open(d / "manifest.json", "w"))
    json.dump({"dataset": dataset, "metrics": {}}, open(d / "scores.json", "w"))
    for sid, v in scores.items():
        json.dump({"sample_id": sid, "dataset": dataset, "score": v, "extra": {"evidence_pages": [1, 2] if int(sid) % 2 else [3]}},
                  open(d / "episodes" / f"{sid}.json", "w"))
    pd.DataFrame([{"usage_id": "agent", "episode_id": "e", "prompt_tokens": 100.0}]).to_parquet(d / "calls.parquet")
    return d


# ---- statistics ------------------------------------------------------------------------------
def test_paired_diff_identical_is_zero():
    units = [f"u{i}" for i in range(40)]
    s = {u: float(i % 2) for i, u in enumerate(units)}
    d = paired_diff(units, {u: u for u in units}, s, s)
    assert d["diff"] == 0 and d["ci95"] == [0.0, 0.0]
    assert d["cand_better"] == d["ref_better"] == 0


def test_cluster_bootstrap_is_wider_than_unit_bootstrap():
    # 10 clusters x 20 units; the difference is all-or-nothing per cluster (strong within-cluster correlation)
    rng = np.random.default_rng(1)
    units, cluster, ref, cand = [], {}, {}, {}
    for c in range(10):
        flip = rng.random() < 0.5
        for k in range(20):
            u = f"c{c}u{k}"
            units.append(u); cluster[u] = f"c{c}"
            ref[u] = 0.0; cand[u] = 1.0 if flip else 0.0
    by_cluster = paired_diff(units, cluster, ref, cand)
    by_unit = paired_diff(units, {u: u for u in units}, ref, cand)
    assert by_cluster["diff"] == pytest.approx(by_unit["diff"])
    w = lambda d: d["ci95"][1] - d["ci95"][0]
    assert w(by_cluster) > 2.5 * w(by_unit)


def test_accuracy_ci_ratio_of_sums_weights_clusters_by_size():
    units = ["a1", "a2", "a3", "b1"]
    cl = {"a1": "a", "a2": "a", "a3": "a", "b1": "b"}
    r = accuracy_ci(units, cl, {"a1": 1, "a2": 1, "a3": 1, "b1": 0})
    assert r["value"] == pytest.approx(0.75) and r["n_clusters"] == 2 and r["n_units"] == 4


@pytest.mark.parametrize("ci,expect", [([0.01, 0.05], "better"), ([-0.01, 0.03], "non-inferior"),
                                       ([-0.08, 0.03], "inconclusive"), ([-0.10, -0.03], "worse"),
                                       ([-0.015, -0.005], "non-inferior")])
def test_verdict(ci, expect):
    assert verdict({"ci95": ci}, delta=0.02) == expect


# ---- end to end on run dirs ------------------------------------------------------------------
def test_androtmem_compare_clusters_by_base_task_and_breaks_down(tmp_path):
    tasks = {f"U{k}__t{k}{v}": [1, 1, 0, 1] for k in range(6) for v in ("", "_01", "_02")}
    gold = {t: {"s0": "tap", "s1": "text", "s2": "tap", "s3": "finish"} for t in tasks}
    ref = make_androtmem_run(tmp_path, "noop_a", tasks, gold)
    ref2 = make_androtmem_run(tmp_path, "noop_b", tasks, gold)
    # candidate loses every `text` step (s1) and saves half the memory
    cand_scores = {t: [1, 0, 0, 1] for t in tasks}
    cand = make_androtmem_run(tmp_path, "text_only", cand_scores, gold, mem_per_call=500.0, policy="hist_images")
    res = compare([str(ref), str(ref2)], [str(cand)], delta=0.02, n_boot=500)
    assert res["runs"]["noop_a"]["n_clusters"] == 6        # 18 episodes, 6 base tasks
    assert res["noise"]["diff"] == 0
    c = res["comparisons"][0]
    assert c["diff"] == pytest.approx(-0.25) and c["verdict"] == "worse"
    assert c["memory_per_call_saving"] == pytest.approx(0.5)
    text = [g for g in res["groups"] if g["dimension"] == "gold_type" and g["group"] == "text"][0]
    assert text["diff"] == pytest.approx(-1.0)              # the positive control fires
    tap = [g for g in res["groups"] if g["dimension"] == "gold_type" and g["group"] == "tap"][0]
    assert tap["diff"] == 0
    assert {g["group"] for g in res["groups"] if g["dimension"] == "position"} <= {"q1", "q2", "q3", "q4", "q5"}
    write_outputs(res, tmp_path / "out")
    for f in ("compare.csv", "groups.csv", "compare.md", "compare.json", "pareto.png"):
        assert (tmp_path / "out" / f).exists()
    md = (tmp_path / "out" / "compare.md").read_text()
    assert "worse" in md and "Noise floor" in md


def test_missing_units_are_paired_on_intersection(tmp_path):
    ref = make_doc_run(tmp_path, "ref", {str(i): float(i % 2) for i in range(10)})
    cand = make_doc_run(tmp_path, "cand", {str(i): float(i % 2) for i in range(8)})  # two questions missing
    res = compare([str(ref)], [str(cand)], n_boot=200)
    c = res["comparisons"][0]
    assert c["n_units"] == 8 and c["ref_only"] == 2 and c["cand_only"] == 0 and c["diff"] == 0
    # dataset files missing -> fallback noted, one cluster per question
    assert any("cluster lookup failed" in n for n in res["runs"]["ref"]["notes"])
    assert res["runs"]["ref"]["n_clusters"] == 10
    ev = {g["group"] for g in res["groups"] if g["dimension"] == "evidence"}
    assert ev == {"single_page", "multi_page"}


def test_delta_below_noise_is_flagged(tmp_path):
    a = make_doc_run(tmp_path, "a", {str(i): float(i % 2) for i in range(30)})
    b = make_doc_run(tmp_path, "b", {str(i): float((i + 1) % 2) for i in range(30)})  # noisy rerun
    res = compare([str(a), str(b)], [], delta=0.02, n_boot=300)
    assert res["noise"]["half_width"] > 0.02
    assert any("noise floor" in n for n in res["notes"])


def test_mixed_datasets_rejected(tmp_path):
    a = make_doc_run(tmp_path, "a", {"0": 1.0}, dataset="slidevqa")
    b = make_doc_run(tmp_path, "b", {"0": 1.0}, dataset="xldocbench")
    with pytest.raises(ValueError):
        compare([str(a)], [str(b)])


def test_task_level_units_are_tasks(tmp_path):
    """--level task: one unit per AndroTMem task (its official TCR score), clustered by base task."""
    import json
    from vagent.profiling.compare import load_run
    d = tmp_path / "run"
    (d / "episodes").mkdir(parents=True)
    json.dump({"dataset": "androtmem"}, open(d / "scores.json", "w"))
    for tid, score in (("U1__a_01", 1.0), ("U1__a_02", 0.0), ("U2__b", 1.0)):
        json.dump({"sample_id": tid, "dataset": "androtmem", "policy": "noop", "score": score,
                   "step_scores": {"1": 1.0, "2": 0.0}, "extra": {"task_id": tid}},
                  open(d / "episodes" / f"{tid}.json", "w"))
    r = load_run(d, "task")
    assert r.metric == "tcr" and r.units == {"U1__a_01": 1.0, "U1__a_02": 0.0, "U2__b": 1.0}
    assert r.cluster["U1__a_02"] == "U1"
