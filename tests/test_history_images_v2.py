"""hist_images_v2: downscaling must cut visual tokens even for images above the processor's max_pixels.

Unit-level (no mock server): the policy's _downscaled is called directly on synthetic images. The existing
e2e test (tests/test_history_images.py::test_downscale_keeps_count_and_cuts_tokens) uses small mock
screenshots that are already below max_pixels, which is why it did not catch the original policy's issue.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image

from vagent.core.types import Kind, Segment
from vagent.memory.history_images import HistoryImagesPolicy
from vagent.memory.history_images_v2 import HistoryImagesPolicyV2
from vagent.memory.protocol_policies import make_policy
from vagent.profiling.registry import SegmentRegistry


def _env(tmp_path):
    return SimpleNamespace(media_dir=tmp_path, registry=SegmentRegistry(episode_id="ep"), episode_id="ep")


def _seg(tmp_path, w, h, sid="ep/obs0001"):
    p = tmp_path / f"{sid.replace('/', '_')}.png"
    Image.new("RGB", (w, h), (200, 200, 200)).save(p)
    return Segment(id=sid, kind=Kind.OBS_IMAGE, step=1, image_path=str(p.resolve()))


@pytest.mark.parametrize("w,h", [(1170, 2600), (1080, 2400), (1440, 3200)])  # phone screenshots > max_pixels
def test_v1_downscale_075_saves_nothing_above_cap(tmp_path, w, h):
    """Documents the original behaviour (kept unchanged for comparison)."""
    env = _env(tmp_path)
    pol = HistoryImagesPolicy(env=env, keep_last=3, old="downscale", scale=0.75)
    seg = _seg(tmp_path, w, h)
    small = pol._downscaled(seg)
    assert pol._img_tokens(small.image_path) == pol._img_tokens(seg.image_path)


@pytest.mark.parametrize("w,h", [(1170, 2600), (1080, 2400), (1440, 3200), (800, 600)])
@pytest.mark.parametrize("scale", [0.75, 0.5])
def test_v2_downscale_cuts_tokens_by_about_scale_squared(tmp_path, w, h, scale):
    env = _env(tmp_path)
    pol = HistoryImagesPolicyV2(env=env, keep_last=3, old="downscale", scale=scale)
    seg = _seg(tmp_path, w, h)
    small = pol._downscaled(seg)
    before, after = pol._img_tokens(seg.image_path), pol._img_tokens(small.image_path)
    assert after < before
    # visual tokens scale ~ with area; allow rounding to 32-px multiples
    assert after == pytest.approx(before * scale * scale, rel=0.15)
    st = pol.store_state()
    assert st["n_downscaled"] == 1 and st["n_downscale_no_saving"] == 0
    assert st["downscale_tokens_before"] == before and st["downscale_tokens_after"] == after
    assert small.meta["downscaled_from"] == seg.id and small.meta["scale_basis"] == "model_input"
    assert small.id != f"{seg.id}@x{scale:g}"  # distinct from the original policy's copies


def test_v2_is_registered_and_v1_unchanged():
    env = SimpleNamespace(registry=None)
    assert isinstance(make_policy("hist_images_v2", env, {"keep_last": 3, "old": "downscale"}), HistoryImagesPolicyV2)
    v1 = make_policy("hist_images", env, {"keep_last": 3, "old": "downscale"})
    assert type(v1) is HistoryImagesPolicy
