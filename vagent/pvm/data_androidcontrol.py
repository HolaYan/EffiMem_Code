"""AndroidControl -> PVM training samples.

Reads the gzip TFRecord shards directly (package `tfrecord`, no TensorFlow; screenshots stay inside the
shards - scratch is near its file-count quota). Each episode: goal, per-step PNG screenshots, actions.
Actions are mapped to our `act` tool format (vagent/envs/replay_env.py ACT_SCHEMA, 0-1000 coordinates),
so the frozen reader is trained on exactly the output format it produces at evaluation. AndroidControl
demonstrations stop at the final screenshot without an explicit "done": a FINISH target is added there
(every episode is a successful demonstration). Low-level step instructions are NOT given to the model
(v1: training inputs must match evaluation inputs).

A sample = (episode, decision step t, recent window W, a legal compression state): observations older
than the recent window are retired and get a budget k in {0, 8, 16, 32, 64} (0 = text only), with
budgets non-increasing with age (an older memory never holds more than a newer one).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from vagent.pvm.encoder import LEVELS

KS = (0,) + LEVELS          # 0 = text only


def map_action(a: dict, w: int, h: int) -> dict:
    """AndroidControl action -> our act-tool arguments (coordinates 0-1000)."""
    t = a.get("action_type")
    rel = lambda v, n: int(round(1000 * float(v) / max(n, 1)))
    if t == "click":
        return {"action": "tap", "x": rel(a["x"], w), "y": rel(a["y"], h)}
    if t == "long_press":
        return {"action": "long_press", "x": rel(a["x"], w), "y": rel(a["y"], h)}
    if t == "scroll":   # AndroidControl's scroll direction is kept as our swipe direction (same naming)
        return {"action": "swipe", "direction": a.get("direction", "down"), "distance": "medium"}
    if t == "input_text":
        return {"action": "text", "value": a.get("text", "")}
    if t == "open_app":
        return {"action": "open_app", "value": a.get("app_name", "")}
    if t == "navigate_back":
        return {"action": "back"}
    if t == "navigate_home":
        return {"action": "home"}
    if t == "wait":
        return {"action": "wait"}
    raise ValueError(f"unknown AndroidControl action {t!r}")


@dataclass
class Episode:
    episode_id: int
    goal: str
    screenshots: list = field(repr=False)        # PNG bytes per step
    sizes: list                                   # [(w, h)] per screenshot
    actions: list                                 # act-tool args; len == len(screenshots) (last = FINISH)


def _items(arr) -> list:
    """A bytes-list feature as a list of bytes: the reader returns a NumPy array of fixed-width byte strings
    (one element per list item; NumPy drops trailing NULs, which PNG and JSON never end with)."""
    if isinstance(arr, (bytes, bytearray)):
        return [bytes(arr)]
    return [bytes(x) for x in arr]


def parse_record(rec: dict) -> Episode | None:
    """None for records that cannot be a training episode (no actions recorded, e.g. empty demonstrations;
    the TFRecord omits empty list features, so the key is missing)."""
    import numpy as np
    if "actions" not in rec or "screenshots" not in rec:
        return None
    shots = _items(rec["screenshots"])
    ws = np.asarray(rec["screenshot_widths"]).reshape(-1).tolist()
    hs = np.asarray(rec["screenshot_heights"]).reshape(-1).tolist()
    acts_raw = [a.decode() for a in _items(rec["actions"])]
    sizes = list(zip(ws, hs))
    acts = [map_action(json.loads(a), *sizes[i]) for i, a in enumerate(acts_raw)]
    acts.append({"action": "FINISH"})
    goal = rec["goal"]
    goal = bytes(goal).decode() if not isinstance(goal, str) else goal
    eid = int(np.asarray(rec["episode_id"]).reshape(-1)[0])
    assert len(acts) == len(shots), (len(acts), len(shots))
    return Episode(eid, goal, shots, sizes, acts)


def iter_episodes(shards, ids: set | None = None):
    """Episodes from gzip TFRecord shards; `ids` restricts to a split (splits.json)."""
    from tfrecord.reader import tfrecord_loader
    for path in shards:
        for rec in tfrecord_loader(str(path), None, compression_type="gzip"):
            ep = parse_record(rec)
            if ep is not None and (ids is None or ep.episode_id in ids):
                yield ep


def sample_state(n_retired: int, rng: random.Random, ks=KS) -> list:
    """Budgets for retired observations, oldest first, non-increasing toward the past (legal state)."""
    ks_sorted = sorted(ks)
    draws = sorted((rng.choice(ks_sorted) for _ in range(n_retired)))   # ascending: oldest gets the smallest
    return draws


def make_samples(ep: Episode, window: int = 2, min_retired: int = 1, per_episode: int = 2,
                 rng: random.Random | None = None) -> list:
    """Decision steps with at least `min_retired` retired observations; one compression state each."""
    rng = rng or random.Random(ep.episode_id)
    cands = [t for t in range(len(ep.actions)) if t - window >= min_retired]
    out = []
    for t in rng.sample(cands, min(per_episode, len(cands))):
        n_ret = t - window
        out.append({"episode_id": ep.episode_id, "t": t, "retired": list(range(n_ret)),
                    "recent": list(range(n_ret, t)), "ks": sample_state(n_ret, rng), "target": ep.actions[t]})
    return out
