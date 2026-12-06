"""Task completion under the two termination semantics (vagent/eval/androtmem_tcr.py), with the official
scorer. Task: 5 steps, final FINISH anchor (step 5) critically depends on step 3; steps 1, 2, 4 are not
critical."""
import json
from pathlib import Path

import pytest

from vagent.eval.androtmem_tcr import first_finish_position, rescore_run, task_success
from vagent.eval.third_party import androtmem

pytestmark = pytest.mark.skipif(not Path("third_party/AndroTMem/evaluation").exists(),
                                reason="official AndroTMem code not fetched")


def _step(i, action, links=None, finish=False):
    st = {"step_index": str(i), "actionForm": {"action": action, "x": None, "y": None, "value": "", "bbox": []},
          "extra_info": {"status": [{"content": "[finish] done" if finish else "ok"}], "links": links or []}}
    return st


STEPS = [_step(1, "open_app"), _step(2, "tap"), _step(3, "text"), _step(4, "tap"),
         _step(5, "FINISH", links=[{"source": "3", "is_critical": True}], finish=True)]


def _preds(actions):
    return {str(i + 1): {"action": {"action": a}} for i, a in enumerate(actions)}


def _scores(correct):
    return {str(i + 1): 1.0 if ok else 0.0 for i, ok in enumerate(correct)}


@pytest.fixture(scope="module")
def sc():
    return androtmem().scorer


def test_first_finish_position_uses_official_aliases(sc):
    norm = sc.normalize_action_type
    assert first_finish_position(STEPS, _preds(["open_app", "tap", "text", "tap", "FINISH"]), norm) == 4
    assert first_finish_position(STEPS, _preds(["open_app", "terminate", "text", "tap", "FINISH"]), norm) == 1
    assert first_finish_position(STEPS, _preds(["open_app", "tap", "text", "tap", "tap"]), norm) is None
    assert first_finish_position(STEPS, {}, norm) is None


def test_clean_finish_counts_under_both(sc):
    out = task_success(STEPS, _scores([1, 1, 1, 1, 1]), _preds(["open_app", "tap", "text", "tap", "FINISH"]), sc)
    assert out["score_official"] == 1.0 and out["score_first_finish"] == 1.0 and out["score"] == 1.0
    assert out["first_finish_step"] == 4 and out["early_finish"] is False


def test_early_repeated_finish_is_official_success_but_not_first_finish(sc):
    # critical step 3 correct, then FINISH on the non-critical step 4 and again on step 5
    preds = _preds(["open_app", "tap", "text", "FINISH", "FINISH"])
    out = task_success(STEPS, _scores([1, 1, 1, 0, 1]), preds, sc)
    assert out["score_official"] == 1.0
    assert out["score_first_finish"] == 0.0        # the episode ended at step 4; step 5 never ran
    assert out["first_finish_step"] == 3 and out["early_finish"] is True
    assert out["score"] == 0.0                     # default protocol = first_finish
    assert task_success(STEPS, _scores([1, 1, 1, 0, 1]), preds, sc, protocol="official")["score"] == 1.0


def test_finish_before_a_critical_step_fails_under_both(sc):
    preds = _preds(["open_app", "FINISH", "FINISH", "FINISH", "FINISH"])
    out = task_success(STEPS, _scores([1, 0, 0, 0, 1]), preds, sc)
    assert out["score_official"] == 0.0 and out["score_first_finish"] == 0.0


def test_no_finish_fails_under_both(sc):
    out = task_success(STEPS, _scores([1, 1, 1, 1, 0]), _preds(["open_app", "tap", "text", "tap", "tap"]), sc)
    assert out["score_official"] == 0.0 and out["score_first_finish"] == 0.0 and out["first_finish_step"] is None


def test_bad_protocol(sc):
    with pytest.raises(ValueError):
        task_success(STEPS, _scores([1] * 5), {}, sc, protocol="loose")


def test_rescore_run_rewrites_episodes_and_metrics(tmp_path, sc):
    run = tmp_path / "run"
    (run / "episodes").mkdir(parents=True)
    rows = lambda acts: [{"step_index": str(i + 1), "task_id": "t1", "prediction": {"action": {"action": a}}}
                         for i, a in enumerate(acts)]
    eps = [{"episode_id": "e1", "sample_id": "t1", "status": "done", "terminated_by": "env_done",
            "step_scores": _scores([1, 1, 1, 0, 1]), "score": 1.0,
            "prediction": rows(["open_app", "tap", "text", "FINISH", "FINISH"])},
           {"episode_id": "e2", "sample_id": "t1__01", "status": "done", "terminated_by": "env_done",
            "step_scores": _scores([1, 1, 1, 1, 1]), "score": 1.0,
            "prediction": rows(["open_app", "tap", "text", "tap", "FINISH"])}]
    for e in eps:
        json.dump(e, open(run / "episodes" / f"{e['episode_id']}.json", "w"))
    json.dump({"dataset": "androtmem", "metrics": {"tcr": 1.0, "ams": 0.9}}, open(run / "scores.json", "w"))
    (run / "predictions.jsonl").write_text("")
    gt = {"t1": {"task_id": "t1", "steps": STEPS}, "t1__01": {"task_id": "t1__01", "steps": STEPS}}

    out = rescore_run(run, gt)
    assert out["n"] == 2 and out["tcr_official"] == 1.0 and out["tcr_first_finish"] == 0.5 and out["tcr"] == 0.5
    e1 = json.load(open(run / "episodes" / "e1.json"))
    assert e1["score"] == 0.0 and e1["score_official"] == 1.0 and e1["first_finish_step"] == 3
    m = json.load(open(run / "scores.json"))["metrics"]
    assert m["tcr"] == 0.5 and m["tcr_official"] == 1.0 and m["tcr_protocol"] == "first_finish" and m["ams"] == 0.9
    pred_rows = [json.loads(l) for l in open(run / "predictions.jsonl")]
    assert {r["sample_id"]: r["score"] for r in pred_rows} == {"t1": 0.0, "t1__01": 1.0}

    out2 = rescore_run(run, gt, protocol="official")
    assert out2["tcr"] == 1.0 and json.load(open(run / "episodes" / "e1.json"))["score"] == 1.0
