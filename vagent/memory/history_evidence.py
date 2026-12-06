"""HistoryEvidencePolicy (2026-10-13): fixed-state diagnostic of HOW a needed old screenshot is shown.

ANALYSIS ONLY (uses gold dependency links; AndroTMem ReplayEnv, teacher probe).

Question (external review 2026-10-13): choosing which old images to keep did not beat recency, not even with
gold dependency labels (results §6, §20). Is the bottleneck the choice, the representation, or the reader?
So: on top of a realistic base (inherited options, e.g. budget 4000 / select recent), every screenshot that the
current gold step links to is taken OUT of its place in the history and shown again, in one representation,
in an evidence block right before the current screenshot (same place in every condition):

  evidence: drop     only removed (reference for "the evidence is gone")
            full     the whole screenshot (restoration of the right old screen)
            crop     the region the agent acted on in that step (gold action bbox, enlarged, full resolution)
            pair     that region on the screen AND on the screen right after it (before / after the action)
            xml      the verbatim on-screen text of that screen (UI XML, no model call)
            filler   the same-size region cut from a screenshot of a DIFFERENT task (length / position matched,
                     content irrelevant)

A dependency whose step has no action region (wait, typing, opening an app) gets no crop / pair / filler; it is
removed and logged (`no_region`), so analyses can restrict to steps whose dependencies all have a region.
Every injected piece is a registered segment (images: obs_image of the source step; headers / xml: memory),
so the ledger credits it and expected_contents() stays exact. Per call, store_state()["evidence_last"] records
the gold position, the dependencies, which were shown, and the injected visual / text size.
"""
from __future__ import annotations

import threading
from pathlib import Path

from vagent.core.types import Kind, Segment
from vagent.memory.history_images import PLACEHOLDER, HistoryImagesPolicy, _url_path, gold_pos_of

EVIDENCE = ("drop", "full", "crop", "pair", "xml", "filler")
HEAD = "[earlier screen (step {step}){what}, shown again because it may matter now]"
WHAT = {"full": "", "crop": ": the region acted on", "pair": ": the region acted on, before and after the action",
        "filler": ": the region acted on", "xml": ": on-screen text"}
MIN_SIDE = 448     # px, crop side at least this (about 196 visual tokens for a square crop)
GROW = 2.0         # crop side = GROW x the action box side


def crop_box(bbox, size, grow: float = GROW, min_side: int = MIN_SIDE):
    """Square-ish box around the action bbox [x1, y1, x2, y2], enlarged and clamped to the image."""
    W, H = size
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = min(W, max(min_side, grow * (x2 - x1)))
    h = min(H, max(min_side, grow * (y2 - y1)))
    left = int(max(0, min(W - w, cx - w / 2)))
    top = int(max(0, min(H - h, cy - h / 2)))
    return left, top, int(left + w), int(top + h)


class HistoryEvidencePolicy(HistoryImagesPolicy):
    name = "hist_evidence"

    def __init__(self, env=None, evidence: str = "drop", xml_max_chars: int = 1000, **cfg):
        super().__init__(env=env, **cfg)
        if evidence not in EVIDENCE:
            raise ValueError(f"hist_evidence.evidence must be one of {EVIDENCE}, got {evidence!r}")
        if self.links is not None:
            raise ValueError("hist_evidence removes / re-injects the dependency screenshots itself; drop `links`")
        self.evidence, self.xml_max_chars = evidence, xml_max_chars
        self._elock = threading.Lock()
        self._ev_segs: dict[str, Segment] = {}      # cache: key -> registered segment (crops, headers, xml)
        self._ev_text_ids: set[str] = set()         # every evidence text segment ever registered
        self._ev_now: set[str] = set()              # evidence text segments in the last prompt
        self.evidence_log: list[dict] = []

    # ---- building blocks ----------------------------------------------------------------------
    def _step(self, pos):
        steps = getattr(self.env, "steps", None) or []
        return steps[pos] if pos is not None and 0 <= pos < len(steps) else None

    def _seg_at(self, pos) -> Segment | None:
        """The registered (original) screenshot of gold position `pos`."""
        index_of = self._index_of()
        for s in list(self.env.registry.by_id.values()):
            if s.is_image and not (s.meta or {}).keys() & {"downscaled_from", "filler_for", "evidence_of",
                                                             "recalled_from"} \
                    and gold_pos_of(s.meta or {}, index_of) == pos:
                return s
        return None

    def _bbox(self, pos):
        b = ((self._step(pos) or {}).get("actionForm") or {}).get("bbox") or []
        return tuple(int(v) for v in b) if len(b) == 4 and b[2] > b[0] and b[3] > b[1] else None

    def _text_seg(self, key: str, text: str, step: int) -> Segment:
        with self._elock:
            if key not in self._ev_segs:
                seg = Segment(id=f"{self.env.episode_id}/evidence/{key}", kind=Kind.MEMORY, step=step, text=text,
                              meta={"evidence": self.evidence})
                self.env.registry.register(seg)
                self._ev_segs[key] = seg
                self._ev_text_ids.add(seg.id)
            return self._ev_segs[key]

    def _crop(self, src: Segment, box, tag: str, of: str) -> Segment:
        key = f"{tag}:{src.id}:{box}"
        with self._elock:
            if key in self._ev_segs:
                return self._ev_segs[key]
        from PIL import Image
        out_dir = Path(getattr(self.env, "media_dir", Path(src.image_path).parent))
        dst = out_dir / f"evidence_{tag}_{src.id.replace('/', '_').replace('@', '_')}_{'_'.join(map(str, box))}.png"
        with Image.open(src.image_path) as im:
            im.convert("RGB").crop(box).save(dst)
        seg = Segment(id=f"{src.id}@{tag}{'x'.join(map(str, box))}", kind=Kind.OBS_IMAGE, step=src.step,
                      image_path=str(dst.resolve()), meta={"evidence_of": of, "crop": list(box)})
        self.env.registry.register(seg)
        with self._elock:
            self._ev_segs[key] = seg
        return seg

    def _xml_text(self, pos) -> str | None:
        from vagent.memory.xml_text import distill, read_xml
        st = self._step(pos)
        if not st:
            return None
        root = getattr(self.env, "xml_root", None) or getattr(self.env, "image_root", None)
        return distill(read_xml(st.get("image_xml"), root), max_chars=self.xml_max_chars).text or None

    def _pieces(self, pos: int, cur: int):
        """[(TextContent-able text segment, [image segments])] for one dependency, or [] (+ reason)."""
        src = self._seg_at(pos)
        if src is None:
            return [], "no_screenshot"
        ev = self.evidence
        if ev == "drop":
            return [], "dropped"
        if ev == "full":
            return [(self._text_seg(f"head:full:{pos}", HEAD.format(step=pos, what=WHAT["full"]), src.step), [src])], None
        if ev == "xml":
            text = self._xml_text(pos)
            if not text:
                return [], "no_xml"
            return [(self._text_seg(f"xml:{pos}", HEAD.format(step=pos, what=WHAT["xml"]) + "\n" + text, src.step), [])], None
        box0 = self._bbox(pos)
        if box0 is None:
            return [], "no_region"
        from PIL import Image
        with Image.open(src.image_path) as im:
            box = crop_box(box0, im.size)
        head = self._text_seg(f"head:{ev}:{pos}", HEAD.format(step=pos, what=WHAT[ev]), src.step)
        if ev == "crop":
            return [(head, [self._crop(src, box, "crop", src.id)])], None
        if ev == "filler":
            f = self._filler(src)
            if f is None:
                return [], "no_filler"
            with Image.open(f.image_path) as im:
                W, H = im.size
            fb = (min(box[0], max(0, W - (box[2] - box[0]))), min(box[1], max(0, H - (box[3] - box[1]))))
            fbox = (fb[0], fb[1], min(W, fb[0] + box[2] - box[0]), min(H, fb[1] + box[3] - box[1]))
            return [(head, [self._crop(f, fbox, "fillercrop", src.id)])], None
        # pair: the region before the action, and the same region on the next screen (if it is still history)
        imgs = [self._crop(src, box, "crop", src.id)]
        nxt = self._seg_at(pos + 1) if pos + 1 < cur else None
        if nxt is not None:
            imgs.append(self._crop(nxt, box, "after", src.id))
        return [(head, imgs)], None

    # ---- view -------------------------------------------------------------------------------
    def filter_view(self, view):
        out = super().filter_view(view)
        from openhands.sdk import ImageContent, TextContent
        deps = sorted(self.current_dependencies())
        cur = getattr(self.env, "cursor", None)
        events = list(out.events)
        cur_ei = None
        for i in range(len(events) - 1, -1, -1):
            content, _ = self._content_of(events[i])
            if content and any(isinstance(c, ImageContent) for c in content):
                cur_ei = i
                break
        log = {"gold_pos": cur, "deps": deps, "evidence": self.evidence, "shown": [], "skipped": {},
               "inj_images": 0, "inj_text_chars": 0}
        if not deps or cur_ei is None:
            with self._elock:
                self._ev_now = set()
                self.evidence_log.append(log)
            return self._finish(out, events)
        index_of = self._index_of()
        by_path = self._segments_by_path()
        # 1. take every dependency screenshot out of its place in the history
        for ei in range(len(events)):
            if ei == cur_ei:
                continue
            content, kind = self._content_of(events[ei])
            if not content:
                continue
            new, changed = [], False
            for c in content:
                if not isinstance(c, ImageContent):
                    new.append(c)
                    continue
                keep = []
                for u in c.image_urls:
                    sg = by_path.get(_url_path(u))
                    if sg is not None and gold_pos_of(sg.meta or {}, index_of) in deps:
                        changed = True
                    else:
                        keep.append(u)
                if keep:
                    new.append(c.model_copy(update={"image_urls": keep}))
                if len(keep) < len(c.image_urls) and not any(isinstance(x, TextContent) and x.text == PLACEHOLDER
                                                             for x in new):
                    new.append(TextContent(text=PLACEHOLDER))
            if changed:
                events[ei] = self._with_content(events[ei], kind, new)
        # 2. the evidence block, right before the current screenshot
        block, now = [], set()
        for pos in deps:
            pieces, why = self._pieces(pos, cur if cur is not None else 10 ** 9)
            if why:
                log["skipped"][pos] = why
                continue
            log["shown"].append(pos)
            for head, imgs in pieces:
                block.append(TextContent(text=head.text))
                now.add(head.id)
                log["inj_text_chars"] += len(head.text)
                if imgs:
                    block.append(ImageContent(image_urls=[Path(s.image_path).as_uri() for s in imgs]))
                    log["inj_images"] += len(imgs)
        if block:
            content, kind = self._content_of(events[cur_ei])
            at = next(j for j, c in enumerate(content) if isinstance(c, ImageContent))
            events[cur_ei] = self._with_content(events[cur_ei], kind, content[:at] + block + content[at:])
        with self._elock:
            self._ev_now = now
            self.evidence_log.append(log)
        return self._finish(out.model_copy(update={"events": events}), events)

    def expected_contents(self) -> set[str] | None:
        ids = super().expected_contents()
        if ids is None:
            return ids
        with self._elock:
            return (ids - self._ev_text_ids) | self._ev_now

    def store_state(self):
        out = super().store_state() or {}
        with self._elock:
            if self.evidence_log:
                out["evidence_last"] = self.evidence_log[-1]
                out["evidence_n"] = len(self.evidence_log)
        return out or None
