"""Sanity check for teacher forcing (probe.mode=teacher): the gold action, converted to `act` arguments
by ReplayEnv.gold_act_args() and mapped back to pixels the way predictions are, must get full credit
from the official AndroTMem step scorer. Run on the cluster (needs the gold file and screenshots):

    python scripts/check_gold_act_args.py --limit 50
    python scripts/check_gold_act_args.py --gt-file data/AndroTMem-Bench/merged_anno_new.jsonl \
        --image-root data/AndroTMem-Bench/imgs --limit 200

Prints the share of gold steps that score 1.0 (should be ~100%; steps with missing images are skipped)
and the action types of the ones that do not.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter

from vagent.core.action_space import CoordinateMapper
from vagent.envs.replay_env import ReplayEnv
from vagent.eval.third_party import androtmem
from vagent.profiling.registry import SegmentRegistry


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-file", default="data/AndroTMem-Bench/merged_anno_new.jsonl")
    ap.add_argument("--image-root", default="data/AndroTMem-Bench/imgs")
    ap.add_argument("--limit", type=int, default=50, help="number of tasks (read in file order)")
    args = ap.parse_args(argv)
    sc = androtmem().scorer
    n = ok = 0
    bad: Counter = Counter()
    examples = []
    media = tempfile.mkdtemp(prefix="gold_check_")
    with open(args.gt_file) as f:
        for i, line in enumerate(f):
            if i >= args.limit:
                break
            task = json.loads(line)
            env = ReplayEnv(f"chk{i}", SegmentRegistry(f"chk{i}"), media, task, args.image_root, CoordinateMapper())
            env.reset()
            while env.current_gold is not None:
                st = env.current_gold
                env.record_action(env.gold_act_args())
                pred = env.records[-1]["prediction"]["action"]
                s = sc.calculate_step_score(pred, st)
                n += 1
                if s >= 1.0:
                    ok += 1
                else:
                    a = (st.get("actionForm") or {}).get("action")
                    bad[a] += 1
                    if len(examples) < 5:
                        examples.append({"task": task.get("task_id"), "step": st["step_index"],
                                         "gold": st.get("actionForm"), "pred": pred, "score": s})
                env.cursor += 1
                env._present()
    print(f"gold steps scored: {n}; full credit: {ok} ({ok / max(n, 1):.1%})")
    if bad:
        print("not full credit, by gold action:", dict(bad))
        for e in examples:
            print(json.dumps(e, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
