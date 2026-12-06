"""hist_text (vagent/memory/history_text.py): history screens as verbatim XML text.

Unit level: filter_view is driven with a hand-built OpenHands-style view. If the OpenHands SDK is not
installed (e.g. a lightweight dev box), a minimal stand-in for the three content classes the policy uses is
registered; on the cluster the real SDK is used.
"""
from __future__ import annotations

import random
import sys
import types
from types import SimpleNamespace

import pytest
from PIL import Image

try:  # the real SDK when available
    from openhands.sdk import ImageContent, TextContent  # noqa: F401
except Exception:  # pragma: no cover - stand-in
    from pydantic import BaseModel

    class ImageContent(BaseModel):
        image_urls: list[str]

    class TextContent(BaseModel):
        text: str

    sdk = types.ModuleType("openhands.sdk")
    sdk.ImageContent, sdk.TextContent = ImageContent, TextContent
    pkg = types.ModuleType("openhands")
    pkg.sdk = sdk
    sys.modules.setdefault("openhands", pkg)
    sys.modules.setdefault("openhands.sdk", sdk)

from pydantic import BaseModel  # noqa: E402

from vagent.core.types import Kind, Segment  # noqa: E402
from vagent.memory.history_images import PLACEHOLDER, HistoryImagesPolicy  # noqa: E402
from vagent.memory.history_text import STATE_HEAD, HistoryTextPolicy  # noqa: E402
from vagent.memory.protocol_policies import make_policy  # noqa: E402
from vagent.profiling.registry import SegmentRegistry  # noqa: E402
from tests.test_xml_text import PHOTO_SCREEN, TEXT_SCREEN, WEBVIEW_SCREEN  # noqa: E402


class Obs(BaseModel):
    content: list


class Ev(BaseModel):
    observation: Obs


class View(BaseModel):
    events: list


def _img(tmp_path, k):
    p = tmp_path / f"shot{k}.png"
    rnd = random.Random(k)
    im = Image.new("RGB", (1080, 2400))
    im.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256)) for _ in range(1080 * 2400 // 400)] * 400)
    im.save(p)
    return p


def _setup(tmp_path, xmls, links=None, cursor=None):
    """One gold step per XML (None = no XML); env at the last step; returns env, view, segments."""
    reg = SegmentRegistry(episode_id="ep")
    steps = []
    for k, x in enumerate(xmls):
        st = {"step_index": "1" if k == 0 else f"uuid-{k}", "image_name": f"shot{k}.png"}
        if x is not None:
            st["image_xml"] = x
        st["extra_info"] = {"links": (links or {}).get(k, [])}
        steps.append(st)
    segs, events = [], []
    for k in range(len(xmls)):
        p = _img(tmp_path, k)
        s = reg.register(Segment(id=f"ep/s{k:03d}_i", kind=Kind.OBS_IMAGE, step=k, image_path=str(p.resolve()),
                                 meta={"gold_step": steps[k]["step_index"], "gold_pos": k}))
        segs.append(s)
        events.append(Ev(observation=Obs(content=[TextContent(text=f"Action recorded for step {k}."),
                                                  ImageContent(image_urls=[p.resolve().as_uri()])])))
    reg.set_step(len(xmls) - 1)
    env = SimpleNamespace(registry=reg, episode_id="ep", steps=steps, media_dir=tmp_path, image_root=tmp_path,
                          xml_root=None, cursor=len(xmls) - 1 if cursor is None else cursor,
                          step_idx=len(xmls) - 1, instruction="buy AirPods")
    env.current_gold = steps[env.cursor]
    return env, View(events=events), segs


def _render(view):
    """[(event index, 'img'|'text', url or text)] of a filtered view."""
    out = []
    for i, ev in enumerate(view.events):
        for c in ev.observation.content:
            if isinstance(c, ImageContent):
                out += [(i, "img", u) for u in c.image_urls]
            else:
                out.append((i, "text", c.text))
    return out


def test_registered():
    assert type(make_policy("hist_text", None, {})) is HistoryTextPolicy
    assert type(make_policy("hist_images", None, {})) is HistoryImagesPolicy


@pytest.mark.parametrize("cfg", [
    {"keep_last": 1},
    {"keep_last": 0},
    {"budget": 2000, "select": "value", "rewrite": "batched"},
    {"budget": 1000, "select": "recent"},
])
def test_without_new_options_identical_to_hist_images(tmp_path, cfg):
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, PHOTO_SCREEN, TEXT_SCREEN, PHOTO_SCREEN])
    a = _render(HistoryImagesPolicy(env=env, **cfg).filter_view(view))
    env2, view2, _ = _setup(tmp_path, [TEXT_SCREEN, PHOTO_SCREEN, TEXT_SCREEN, PHOTO_SCREEN])
    b = _render(HistoryTextPolicy(env=env2, **cfg).filter_view(view2))
    assert a == b


def test_all_history_as_xml_text(tmp_path):
    """Condition a: keep_last 0 + old xml_text; screens without XML fall back to the placeholder."""
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN, None, PHOTO_SCREEN, TEXT_SCREEN])
    pol = HistoryTextPolicy(env=env, keep_last=0, old="xml_text")
    assert not pol.needs_aux_llm
    out = _render(pol.filter_view(view))
    imgs = [x for x in out if x[1] == "img"]
    assert len(imgs) == 1 and imgs[0][0] == 3                      # only the current screen stays an image
    texts = [t for _i, k, t in out if k == "text"]
    assert any(t.startswith("[earlier screen (step 0), on-screen text:") and "¥1599" in t for t in texts)
    assert PLACEHOLDER in texts                                    # step 1 had no XML
    st = pol.store_state()
    assert st["n_xml_text"] == 2 and st["n_xml_missing"] == 1 and "n_summary_calls" not in st
    exp = pol.expected_contents()
    assert f"{segs[0].id}@xml" in exp and segs[0].id not in exp and segs[3].id in exp
    assert env.registry.by_id[f"{segs[0].id}@xml"].kind == Kind.OBS_TEXT


def test_budget_evicted_become_text(tmp_path):
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN, PHOTO_SCREEN, TEXT_SCREEN, PHOTO_SCREEN])
    pol = HistoryTextPolicy(env=env, budget=1000, select="value", rewrite="batched", old="xml_text", low_water=1.0)
    out = _render(pol.filter_view(view))
    assert sum(1 for x in out if x[1] == "img") == 2              # one history image (~968 tokens) + current
    assert sum(1 for x in out if x[1] == "text" and x[2].startswith("[earlier screen")) == 2


def test_convert_coverage_turns_text_screens_into_text_regardless_of_budget(tmp_path):
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN, PHOTO_SCREEN, WEBVIEW_SCREEN, TEXT_SCREEN])
    pol = HistoryTextPolicy(env=env, budget=100000, select="value", rewrite="batched", old="xml_text",
                            convert="coverage", coverage_min=0.8)
    out = _render(pol.filter_view(view))
    img_events = sorted(i for i, k, _ in out if k == "img")
    assert img_events == [1, 2, 3]                                 # photo + webview kept, text screen 0 -> text
    assert pol.store_state()["n_forced_text"] == 1


def test_w_text_evicts_text_heavy_screens_first(tmp_path):
    xmls = [PHOTO_SCREEN, TEXT_SCREEN, PHOTO_SCREEN]               # history = steps 0, 1; current = 2
    kept = {}
    for w in (0.0, 1.0):
        env, view, segs = _setup(tmp_path, xmls)
        pol = HistoryTextPolicy(env=env, budget=1000, select="value", rewrite="batched", old="xml_text",
                                low_water=1.0, w_text=w)
        out = _render(pol.filter_view(view))
        kept[w] = sorted(i for i, k, _ in out if k == "img" and i < 2)
    assert kept[0.0] == [1]   # value = recency (+ constants): the newer (text) screen is kept
    assert kept[1.0] == [0]   # the text screen loses w_text * coverage and is evicted to text instead


def test_oracle_state_lists_linked_earlier_screens_before_current(tmp_path):
    links = {3: [{"source": "1", "relation": "context_use"}, {"source": "uuid-1", "relation": "env_prerequisite"},
                 {"source": "uuid-2", "relation": "entity_binding"}]}
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN, PHOTO_SCREEN, PHOTO_SCREEN, PHOTO_SCREEN], links=links)
    pol = HistoryTextPolicy(env=env, budget=100000, select="value", rewrite="batched", oracle_state=True)
    out = pol.filter_view(view)
    cur = out.events[-1].observation.content
    i_state = next(j for j, c in enumerate(cur) if isinstance(c, TextContent) and c.text.startswith(STATE_HEAD))
    i_img = next(j for j, c in enumerate(cur) if isinstance(c, ImageContent))
    assert i_state < i_img
    state = cur[i_state].text
    assert "- screen 1:" in state and "¥1599" in state and "screen 2:" not in state  # env_prerequisite ignored
    assert "- screen 3:" in state                                                 # entity_binding kept
    sid = next(s.id for s in env.registry.by_id.values() if s.meta.get("oracle_state"))
    assert sid in pol.expected_contents()
    # at an earlier cursor screen 3 is not in the past yet: a new block, and the old one is not expected
    env.cursor = 2
    out = pol.filter_view(view)
    state2 = next(c.text for c in out.events[-1].observation.content
                  if isinstance(c, TextContent) and c.text.startswith(STATE_HEAD))
    assert "- screen 1:" in state2 and "- screen 3:" not in state2
    exp = pol.expected_contents()
    assert sid not in exp and any(s.meta.get("oracle_state") and s.id in exp for s in env.registry.by_id.values())


def test_oracle_state_absent_when_nothing_needed(tmp_path):
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, PHOTO_SCREEN])
    pol = HistoryTextPolicy(env=env, oracle_state=True)
    out = pol.filter_view(view)
    assert not any(isinstance(c, TextContent) and c.text.startswith(STATE_HEAD)
                   for ev in out.events for c in ev.observation.content)


def test_btext_dependency_screens_as_text(tmp_path):
    """B-text: links drop + xml_text replaces only the current step's dependency screenshot."""
    links = {3: [{"source": "1", "relation": "entity_binding"}]}
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN, PHOTO_SCREEN, TEXT_SCREEN, PHOTO_SCREEN], links=links)
    pol = HistoryTextPolicy(env=env, links="drop", old="xml_text")
    out = _render(pol.filter_view(view))
    assert sorted(i for i, k, _ in out if k == "img") == [1, 2, 3]
    assert any(k == "text" and t.startswith("[earlier screen (step 0)") for i, k, t in out if i == 0)


@pytest.mark.parametrize("cfg,msg", [
    ({"convert": "coverage", "budget": 1000, "rewrite": "batched", "coverage_min": 0.8}, "old: xml_text"),
    ({"convert": "coverage", "old": "xml_text", "coverage_min": 0.8}, "rewrite: batched"),
    ({"convert": "coverage", "old": "xml_text", "budget": 1000, "rewrite": "batched"}, "coverage_min"),
    ({"w_text": 0.5, "budget": 1000, "select": "value", "rewrite": "batched"}, "old: xml_text"),
    ({"w_text": 0.5, "old": "xml_text", "budget": 1000, "select": "recent"}, "select: value"),
    ({"convert": "always"}, "none|coverage"),
])
def test_bad_config(cfg, msg):
    with pytest.raises(ValueError, match=msg):
        HistoryTextPolicy(env=None, **cfg)


def test_text_in_budget_shares_the_budget(tmp_path):
    """text_in_budget: evicted screens become text first; the texts count too, and with a tiny budget the
    lowest-value texts are dropped as well (placeholder)."""
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = HistoryTextPolicy(env=env, budget=1000, select="value", rewrite="batched", old="xml_text",
                            low_water=1.0, text_in_budget=True, text_tokenizer="approx")
    out = _render(pol.filter_view(view))
    texts = [t for _i, k, t in out if k == "text" and t.startswith("[earlier screen")]
    assert sum(1 for x in out if x[1] == "img") == 1 and len(texts) == 3   # all history -> text, all fit
    st = pol.store_state()
    assert st["n_as_text"] == 3 and st["n_text_dropped"] == 0 and 0 < st["text_tokens_held"] <= 1000

    env, view, segs = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = HistoryTextPolicy(env=env, budget=1, select="value", rewrite="batched", old="xml_text",
                            low_water=1.0, text_in_budget=True, text_tokenizer="approx")
    out = _render(pol.filter_view(view))
    texts = [t for _i, k, t in out if k == "text"]
    assert not any(t.startswith("[earlier screen (") for t in texts) and PLACEHOLDER in texts
    st = pol.store_state()
    assert st["n_text_dropped"] == 3
    # 2026-10-27: dropped items still cost their placeholder (paper §3.1; = the training allocator)
    assert st["placeholder_tokens_held"] == 3 * pol._placeholder_tokens() > 0


def test_text_in_budget_thumbnail_ladder(tmp_path):
    """hist_text_thumb + text_in_budget: evicted screens go image -> text + thumbnail -> text -> dropped, the
    thumbnail charged its real visual tokens; a downgraded screen keeps its text but loses the thumbnail."""
    from vagent.memory.history_text_thumb import HistoryTextThumbPolicy

    def run(budget):
        env, view, _segs = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
        pol = HistoryTextThumbPolicy(env=env, budget=budget, select="value", rewrite="batched", old="xml_text",
                                     low_water=1.0, text_in_budget=True, text_tokenizer="approx", thumb_tokens=64)
        out = _render(pol.filter_view(view))
        texts = [t for _i, k, t in out if k == "text" and t.startswith("[earlier screen (")]
        thumbs = [u for _i, k, u in out if k == "img" and "thumb64_" in u]
        return pol, texts, thumbs

    pol, texts, thumbs = run(1000)                     # roomy: every history screen as text + thumbnail
    assert len(texts) == 3 and len(thumbs) == 3 and pol.store_state()["n_downgraded"] == 0
    text_cost = sum(pol._ttok_cache.values())
    pol, texts, thumbs = run(text_cost + 10)           # room for the texts, not for their thumbnails
    st = pol.store_state()
    assert len(texts) == 3 and st["n_downgraded"] >= 1 and len(thumbs) == 3 - st["n_downgraded"]
    assert st["n_text_dropped"] == 0
    pol, texts, thumbs = run(1)                        # nothing fits: texts and thumbnails gone
    assert not texts and not thumbs and pol.store_state()["n_text_dropped"] == 3


def test_text_in_budget_needs_text_and_batched():
    with pytest.raises(ValueError):
        HistoryTextPolicy(budget=1000, rewrite="batched", text_in_budget=True)          # old: drop
    with pytest.raises(ValueError):
        HistoryTextPolicy(budget=1000, old="xml_text", text_in_budget=True)             # every_step


def _pol(env, **kw):
    base = dict(budget=1, select="value", rewrite="batched", old="xml_text", low_water=1.0, text_in_budget=True,
                text_tokenizer="approx")
    return HistoryTextPolicy(env=env, **{**base, **kw})


def test_min_text_chars_keeps_a_short_text_instead_of_dropping(tmp_path):
    """v2: image -> text -> short text -> dropped; with a budget that holds only short texts, every history
    screen keeps its first characters instead of a placeholder."""
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = _pol(env, budget=10**6, min_text_chars=40)
    pol.filter_view(view)
    full, short = pol._ladder(segs[0].image_path, pol._segments_by_path())
    assert 0 < short < full
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = _pol(env, budget=3 * short, min_text_chars=40)
    out = _render(pol.filter_view(view))
    texts = [t for _i, k, t in out if k == "text"]
    assert sum(t.startswith("[earlier screen (step") and "first text" in t for t in texts) == 3
    assert PLACEHOLDER not in texts
    ids = pol.expected_contents()
    assert all(f"{s.id}@short" in ids for s in segs[:3]) and not any(f"{s.id}@xml" in ids for s in segs[:3])


def test_protect_recent_keeps_the_last_observations_as_images(tmp_path):
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN] * 5)
    pol = _pol(env, protect_recent=2)
    out = _render(pol.filter_view(view))
    imgs = [u for _i, k, u in out if k == "img"]
    assert imgs == [f"file://{segs[k].image_path}" for k in (2, 3, 4)]
    assert pol.store_state()["n_protected"] == 2


def test_thin_text_images_are_moved_down_last(tmp_path):
    """A screen whose text is small compared with its image (PHOTO_SCREEN) keeps its image while the others
    turn into text."""
    env, view, segs = _setup(tmp_path, [PHOTO_SCREEN, TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = _pol(env, thin_text=0.2)
    pol.filter_view(view)
    by_path = pol._segments_by_path()
    img = pol._img_tokens(segs[0].image_path)
    thin = [s for s in segs[:3] if pol._text_tokens(s.image_path, by_path) < 0.2 * img]
    assert thin, "fixture: PHOTO_SCREEN should have thin text"
    env, view, segs = _setup(tmp_path, [PHOTO_SCREEN, TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = _pol(env, thin_text=0.2, budget=img + 10**4, low_water=0.5)
    out = _render(pol.filter_view(view))
    imgs = [u for _i, k, u in out if k == "img"]
    assert f"file://{segs[0].image_path}" in imgs


def test_progress_note_lists_viewed_pages_after_an_eviction(tmp_path):
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN] * 4)
    for k, s in enumerate(segs):
        s.meta.update({"doc_id": "a.pdf", "page": k + 1})
    pol = _pol(env, budget=10**6, progress_note=True)
    assert not any(t.startswith("[pages viewed") for _i, k, t in _render(pol.filter_view(view)) if k == "text")
    pol = _pol(env, budget=1, progress_note=True)
    out = _render(pol.filter_view(view))
    notes = [(i, t) for i, k, t in out if k == "text" and t.startswith("[pages viewed")]
    assert len(notes) == 1 and notes[0][0] == len(segs) - 1          # in the current observation
    assert "pages 1-4" in notes[0][1] and "as images: 4" in notes[0][1] and "view_pages" in notes[0][1]
    assert any(s.id.endswith("progress0001") for s in pol.env.registry.by_id.values())
    assert notes and pol._prog_current in pol.expected_contents()


def test_keep_cropped_never_drops_the_text_of_a_cropped_page(tmp_path):
    """method v7 (2026-10-26): pages 1-4 viewed, a crop of page 2 taken (segment 4); with a budget that holds
    nothing, every page text is dropped except page 2's, which stays as text; the crop itself is not protected."""
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN] * 6)
    for k, s in enumerate(segs[:4]):
        s.meta.update({"doc_id": "a.pdf", "page": k + 1})
    segs[4].meta.update({"doc_id": "a.pdf", "page": 2, "crop": [0, 0, 100, 100]})
    pol = _pol(env, budget=1)
    out = _render(pol.filter_view(view))
    assert not any(k == "text" and "on-screen text" in t for _i, k, t in out[:-1])
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN] * 6)
    for k, s in enumerate(segs[:4]):
        s.meta.update({"doc_id": "a.pdf", "page": k + 1})
    segs[4].meta.update({"doc_id": "a.pdf", "page": 2, "crop": [0, 0, 100, 100]})
    pol = _pol(env, budget=1, keep_cropped=True)
    out = _render(pol.filter_view(view))
    texts = [(i, t) for i, k, t in out if k == "text" and "on-screen text" in t]
    assert [i for i, _t in texts] == [1]                      # page 2's text, nothing else
    st = pol.store_state()
    assert st["n_kept_cropped"] >= 1 and st["n_as_text"] == 1 and st["n_text_dropped"] == 4
    with pytest.raises(ValueError):
        HistoryTextPolicy(budget=1000, rewrite="batched", old="xml_text", keep_cropped=True)


def test_v2_options_need_text_in_budget():
    for kw in ({"protect_recent": 2}, {"thin_text": 0.2}, {"min_text_chars": 40}):
        with pytest.raises(ValueError):
            HistoryTextPolicy(budget=1000, rewrite="batched", old="xml_text", **kw)


def test_action_log_names_tap_targets():
    """method v3 (2026-10-23): tap targets named from the UI XML at the tapped pixel."""
    from types import SimpleNamespace
    from vagent.memory.history_text import HistoryTextPolicy
    xml = ('<hierarchy><node text="" content-desc="" bounds="[0,0][1000,2000]">'
           '<node text="" content-desc="" clickable="true" bounds="[100,100][400,200]">'
           '<node text="Add to cart" content-desc="" bounds="[150,120][350,180]" /></node>'
           '<node text="" content-desc="Search" bounds="[500,100][600,200]" /></node></hierarchy>')
    env = SimpleNamespace(steps=[{"step_index": "a", "image_xml": xml}, {"step_index": "b", "image_xml": xml}],
                          records=[{"step_index": "a", "raw_action": {"action": "tap", "x": 1, "y": 1},
                                    "prediction": {"action": {"x": 120, "y": 110}}},
                                   {"step_index": "b", "raw_action": {"action": "text", "value": "watch"},
                                    "prediction": {"action": {}}}],
                          xml_root=None, image_root=None)
    pol = HistoryTextPolicy(env=env, old="xml_text", action_log=10)
    text = pol._action_log_text()
    assert '1. tap "Add to cart"' in text and '2. type "watch"' in text
    assert pol._label_at(0, 550, 150) == "Search" and pol._label_at(0, 900, 1900) == ""


def test_final_restore_validation():
    import pytest
    from vagent.memory.history_text import HistoryTextPolicy
    with pytest.raises(ValueError):
        HistoryTextPolicy(old="pdf_text", budget=100, rewrite="batched", final_restore=2)


def test_vision_counter_block_selects_the_reader_rule(tmp_path):
    """v10: `vision: {counter: ...}` in policy_cfg makes the ladder price images with the reader's rule."""
    env, view, segs = _setup(tmp_path, ["<a/>", "<b/>"])
    path = str(_img(tmp_path, 0))  # 1080 x 2400 like an AndroTMem screenshot
    qwen = HistoryTextPolicy(env=env, budget=8000, old="xml_text", text_tokenizer="approx")
    internvl = HistoryTextPolicy(env=env, budget=8000, old="xml_text", text_tokenizer="approx",
                                 vision={"counter": "internvl", "max_dynamic_patch": 6})
    pixtral = HistoryTextPolicy(env=env, budget=8000, old="xml_text", text_tokenizer="approx", vision={"counter": "pixtral"})
    assert qwen._img_tokens(path) == 968
    assert internvl._img_tokens(path) == 3 * 256 + 2
    assert pixtral._img_tokens(path) == (29 + 1) * 64 + 1


# ---- v10 (2026-10-28): Full+T reference and the matched-budget thumbnail comparator ------------------------------
def test_full_text_keeps_every_image_and_adds_its_text(tmp_path):
    env, view, segs = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = HistoryTextPolicy(env=env, old="xml_text", full_text=True, text_tokenizer="approx")
    out = _render(pol.filter_view(view))
    imgs = [x for x in out if x[1] == "img"]
    notes = [k for k, x in enumerate(out) if x[1] == "text" and x[2].startswith("[earlier screen")]
    assert len(imgs) == 3 and len(notes) == 2            # nothing evicted, one note per history screen
    assert all(out[k - 1][1] == "img" for k in notes)    # each note right after its image
    assert out[-1][1] == "img"                           # the current observation is untouched
    assert pol.store_state()["n_full_text"] == 2
    exp = pol.expected_contents()
    assert all(m.id in exp for m in pol._summaries.values())   # the notes count as in the prompt
    with pytest.raises(ValueError):
        HistoryTextPolicy(env=env, old="xml_text", full_text=True, budget=8000, select="value", rewrite="batched")


def test_thumb_ladder_middle_rung_is_a_charged_thumbnail(tmp_path):
    cfg = {"select": "recent", "rewrite": "batched", "low_water": 1.0, "thumb_tokens": 64, "text_tokenizer": "approx"}
    # two history images (968 each) over an 1100 budget: the oldest drops one rung to a ~64-token thumbnail
    env, view, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol = make_policy("hist_thumb_ladder", env, {**cfg, "budget": 1100})
    out = _render(pol.filter_view(view))
    imgs = [u for _i, k, u in out if k == "img"]
    assert len(imgs) == 3 and sum("thumb64_" in u for u in imgs) == 1
    assert not any(k == "text" and t == PLACEHOLDER for _i, k, t in out)
    st = pol.store_state()
    assert st["n_thumbs"] == 1 and 40 <= st["thumb_tokens_total"] <= 90 and "n_xml_text" not in st
    # a 100-token budget: both become thumbnails, then the oldest thumbnail drops to the placeholder
    env2, view2, _ = _setup(tmp_path, [TEXT_SCREEN, TEXT_SCREEN, TEXT_SCREEN])
    pol2 = make_policy("hist_thumb_ladder", env2, {**cfg, "budget": 100})
    out2 = _render(pol2.filter_view(view2))
    imgs2 = [u for _i, k, u in out2 if k == "img"]
    assert len(imgs2) == 2 and sum("thumb64_" in u for u in imgs2) == 1
    assert sum(1 for _i, k, t in out2 if k == "text" and t == PLACEHOLDER) == 1
    with pytest.raises(ValueError):
        make_policy("hist_thumb_ladder", env2, {**cfg, "budget": 100, "old": "xml_text"})
