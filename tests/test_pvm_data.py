"""AndroidControl -> PVM samples: action mapping, legal compression states, sample layout, real shard read."""
from __future__ import annotations

import random
from pathlib import Path

import pytest

from vagent.pvm.data_androidcontrol import Episode, iter_episodes, make_samples, map_action, sample_state

SHARD = Path("data/AndroidControl/android_control-00000-of-00020")


def test_map_action():
    assert map_action({"action_type": "click", "x": 540, "y": 1200}, 1080, 2400) == {"action": "tap", "x": 500, "y": 500}
    assert map_action({"action_type": "input_text", "text": "hi"}, 1, 1) == {"action": "text", "value": "hi"}
    assert map_action({"action_type": "navigate_back"}, 1, 1) == {"action": "back"}
    assert map_action({"action_type": "open_app", "app_name": "Zoho Meeting"}, 1, 1)["value"] == "Zoho Meeting"
    with pytest.raises(ValueError):
        map_action({"action_type": "teleport"}, 1, 1)


def test_states_are_legal():
    rng = random.Random(0)
    for n in range(1, 12):
        ks = sample_state(n, rng)
        assert len(ks) == n and ks == sorted(ks)                # oldest first, never more than a newer one
        assert set(ks) <= {0, 8, 16, 32, 64}


def test_samples_layout():
    ep = Episode(7, "g", [b""] * 8, [(1080, 2400)] * 8, [{"action": "tap"}] * 7 + [{"action": "FINISH"}])
    s = make_samples(ep, window=2, per_episode=10, rng=random.Random(1))
    assert {x["t"] for x in s} == {3, 4, 5, 6, 7}
    for x in s:
        assert x["retired"] + x["recent"] == list(range(x["t"])) and len(x["recent"]) == 2
        assert len(x["ks"]) == len(x["retired"]) and x["target"] == ep.actions[x["t"]]


@pytest.mark.skipif(not SHARD.exists(), reason="AndroidControl not downloaded")
def test_real_shard_first_episode():
    ep = next(iter_episodes([SHARD]))
    assert ep.goal and len(ep.screenshots) == len(ep.actions) == len(ep.sizes)
    assert ep.screenshots[0][:8] == b"\x89PNG\r\n\x1a\n" and ep.actions[-1] == {"action": "FINISH"}
    assert all(set(a) >= {"action"} for a in ep.actions)


def test_record_without_actions_is_skipped():
    from vagent.pvm.data_androidcontrol import parse_record
    assert parse_record({"goal": b"g", "screenshots": [b"x"], "episode_id": [3]}) is None
