"""Recorded reference trajectories -> slots and their alternative renderings (v8, 2026-10-26).

A reference run is any run directory with recorded requests (profiling.save_requests, the default). For every
agent call we take the exact recorded prompt (messages + tools) and the recorded assistant reply (the reference
output y_t). History slots are the image URLs in every image-bearing message except the last one (the current
observation). Each slot has up to three alternatives, rendered with the SAME templates and text sources as the
in-place policy (vagent/memory/history_text.py):
    text         XML_NOTE / PDF_NOTE with the distilled UI-XML text or PDF text layer (xml_max_chars)
    short        XML_SHORT / PDF_SHORT with the first min_text_chars characters
    placeholder  PLACEHOLDER
GUI screens are mapped to their UI XML through the task's step records (image_name -> image_xml); document pages
and crops are read from the tool-result message that precedes the image ("[doc page p]" / "[doc page p crop [..]]").
"""
from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from vagent.memory.bank import REPS, Bank, doc_notes, gui_notes  # noqa: F401  (REPS re-exported)
from vagent.memory.history_images import PLACEHOLDER
from vagent.profiling.recorder import load_request
_DOC_LABEL = re.compile(r"^\[(?P<doc>.+?) page (?P<page>\d+)(?: crop \[(?P<crop>[^\]]*)\])?\]$")


@dataclass
class Slot:
    msg_i: int            # message index in the recorded prompt
    part_i: int           # content-part index of the image_url part
    url: str
    group: int            # index among image-bearing messages (0 = first observation)
    step: int             # agent step shown in the replacement note
    source: dict          # GUI: {"image_name", "has_xml"}; docs: {"doc_id", "page", "crop"}
    text: str | None = None    # the source-text note (XML_NOTE / PDF_NOTE); None when the source has no text
    short: str | None = None   # legacy short note
    texts: dict = field(default_factory=dict)   # legacy view: rep -> replacement text (None: unavailable)


@dataclass
class Call:
    call_id: str
    step: int
    episode_id: str
    request: dict         # messages + tools (+ model ...)
    reply: dict           # the recorded assistant message (reference output)
    prompt_tokens: int | None
    slots: list[Slot]
    n_groups: int
    current: list[dict] = field(default_factory=list)   # v11: page labels of the current observation (documents)


def _url_path(url: str) -> str | None:
    if url.startswith("file://"):
        return url[len("file://"):]
    return None if url.startswith("data:") else url


def image_groups(messages: list[dict]) -> list[tuple[int, list[tuple[int, str]]]]:
    """[(message index, [(part index, url)])] for every image-bearing message, in order."""
    out = []
    for mi, m in enumerate(messages):
        c = m.get("content")
        if not isinstance(c, list):
            continue
        imgs = [(pi, p["image_url"]["url"]) for pi, p in enumerate(c) if p.get("type") == "image_url"]
        if imgs:
            out.append((mi, imgs))
    return out


def _agent_step_before(messages: list[dict], mi: int) -> int:
    """Agent steps before message mi = assistant messages with tool calls (native) or any assistant message."""
    native = any(m.get("tool_calls") for m in messages if m.get("role") == "assistant")
    return sum(1 for m in messages[:mi] if m.get("role") == "assistant" and (m.get("tool_calls") or not native))


def _doc_labels_before(messages: list[dict], mi: int) -> list[dict]:
    """The page/crop labels of the tool-result message right before the image message mi (documents)."""
    for j in range(mi - 1, -1, -1):
        m = messages[j]
        if m.get("role") != "tool":
            if m.get("role") == "user":
                continue
            break
        c = m.get("content")
        texts = [c] if isinstance(c, str) else [p.get("text", "") for p in c if p.get("type") == "text"]
        out = []
        for t in texts:
            for line in str(t).splitlines():
                mm = _DOC_LABEL.match(line.strip())
                if mm:
                    crop = mm.group("crop")
                    out.append({"doc_id": mm.group("doc"), "page": int(mm.group("page")),
                                "crop": [float(x) for x in crop.split(",")] if crop else None})
        if out:
            return out
        break
    return []


class ReferenceRun:
    """Lazy access to one recorded run: calls per episode, with slots rendered through the dataset's env."""

    def __init__(self, run_dir: str | Path, xml_max_chars: int = 1000, min_text_chars: int = 120,
                 doc_xml_max_chars: int | None = None):
        self.run_dir = Path(run_dir)
        self.manifest = json.loads((self.run_dir / "manifest.json").read_text())
        self.dataset_cfg = self.manifest["dataset"]
        self.run_cfg = dict(self.manifest["run"])
        self.run_cfg.setdefault("serve", self.manifest.get("serve") or {})
        self.kind = "doc" if self.dataset_cfg["name"] in ("mmlongbench_doc", "longdocurl", "xldocbench", "slidevqa") else "app"
        self.xml_max_chars = int(doc_xml_max_chars if (doc_xml_max_chars and self.kind == "doc") else xml_max_chars)
        self.min_text_chars = int(min_text_chars)
        self._adapter = None
        self._samples = None
        self._tmp = None
        self.task_text_of: dict[str, str] = {}   # v11: episode -> task instruction / question (filled by calls(render=True))
        self.calls_by_episode: dict[str, list[dict]] = {}
        for line in open(self.run_dir / "calls.jsonl"):
            if not line.strip():
                continue
            c = json.loads(line)
            if c.get("usage_id", "agent") != "agent" or c.get("error"):
                continue
            if load_request(self.run_dir, c["call_id"], c["episode_id"]) is None:
                continue
            self.calls_by_episode.setdefault(c["episode_id"], []).append(c)
        for v in self.calls_by_episode.values():
            v.sort(key=lambda c: (c.get("step") or 0, c.get("t_start") or 0))

    # ---- dataset access ------------------------------------------------------------------------
    @property
    def adapter(self):
        if self._adapter is None:
            from vagent.datasets import get_adapter
            self._adapter = get_adapter(self.dataset_cfg, self.run_cfg)
        return self._adapter

    def sample(self, sample_id: str):
        if self._samples is None:
            self._samples = {s.id: s for s in self.adapter.load_all()}
        return self._samples[sample_id]

    def episodes(self) -> list[dict]:
        return [json.loads(f.read_text()) for f in sorted((self.run_dir / "episodes").glob("*.json"))]

    def _env(self, episode: dict):
        from vagent.profiling.registry import SegmentRegistry
        if self._tmp is None:
            self._tmp = Path(tempfile.mkdtemp(prefix="labels_env_"))
        eid = episode["episode_id"]
        return self.adapter.make_env(self.sample(episode["sample_id"]), eid, SegmentRegistry(eid), self._tmp / eid)

    # ---- rendering -----------------------------------------------------------------------------
    def _gui_texts(self, env, path: str, step: int) -> tuple[dict, dict]:
        from vagent.memory.xml_text import read_xml
        name = Path(path).name
        st = next((s for s in (getattr(env, "task", None) or {}).get("steps", []) if s.get("image_name") == name), None)
        xml = read_xml(st.get("image_xml"), getattr(env, "xml_root", None)) if st else None
        text, short = gui_notes(xml, step, self.xml_max_chars, self.min_text_chars)
        return {"text": text, "short": short, "placeholder": PLACEHOLDER}, {"image_name": name, "has_xml": bool(xml)}

    def _doc_texts(self, env, label: dict | None, step: int) -> tuple[dict, dict]:
        if not label:
            return {"text": None, "short": None, "placeholder": PLACEHOLDER}, {"doc_id": None, "page": None, "crop": None}
        doc = (getattr(env, "docs", None) or {}).get(label["doc_id"])
        text, short = doc_notes(doc, label["doc_id"], label["page"], label["crop"], step, self.xml_max_chars, self.min_text_chars)
        return {"text": text, "short": short, "placeholder": PLACEHOLDER}, dict(label)

    def calls(self, episode: dict, render: bool = True) -> list[Call]:
        """All agent calls of an episode with their history slots (rendered unless render=False)."""
        recs = self.calls_by_episode.get(episode["episode_id"], [])
        env = self._env(episode) if (render and recs) else None
        if env is not None:
            self.task_text_of[episode["episode_id"]] = str(getattr(env, "instruction", None) or getattr(env, "question", None) or "")
        out = []
        try:
            for c in recs:
                r = load_request(self.run_dir, c["call_id"], c["episode_id"])
                req, resp = r["request"], r.get("response") or {}
                try:
                    reply = resp["choices"][0]["message"]
                except (KeyError, IndexError, TypeError):
                    continue
                msgs = req["messages"]
                groups = image_groups(msgs)
                slots = []
                for g, (mi, imgs) in enumerate(groups[:-1]):
                    step = _agent_step_before(msgs, mi)
                    labels = _doc_labels_before(msgs, mi) if self.kind == "doc" else []
                    for k, (pi, url) in enumerate(imgs):
                        path = _url_path(url) or url
                        if render:
                            if self.kind == "doc":
                                texts, src = self._doc_texts(env, labels[k] if k < len(labels) else None, step)
                            else:
                                texts, src = self._gui_texts(env, path, step)
                        else:   # v11: the source identity is cheap and needed by the controller's features
                            texts = {}
                            if self.kind == "doc":
                                src = dict(labels[k]) if k < len(labels) else {"doc_id": None, "page": None, "crop": None}
                            else:
                                src = {"image_name": Path(path).name}
                        slots.append(Slot(mi, pi, url, g, step, src, texts.get("text"), texts.get("short"), texts))
                current = _doc_labels_before(msgs, groups[-1][0]) if (self.kind == "doc" and groups) else []
                out.append(Call(c["call_id"], int(c.get("step") or 0), c["episode_id"],
                                {k: v for k, v in req.items() if k in ("messages", "tools", "model")},
                                reply, c.get("prompt_tokens"), slots, len(groups), current))
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass
        return out


def replace_slot(messages: list[dict], slot: Slot, text: str) -> list[dict]:
    """A copy of the prompt with the slot's image part replaced by one text part (same position)."""
    return render_assignment(messages, [slot], [[{"type": "text", "text": text}]])


def render_assignment(messages: list[dict], slots: list[Slot], parts_per_slot: list[list[dict]]) -> list[dict]:
    """A copy of the prompt where each slot's image part is replaced by the given content parts (in place; a
    slot rendered as `img` keeps its single image part). Slots of one message are handled together so part
    indices stay valid."""
    out = [dict(m) for m in messages]
    by_msg: dict[int, list[tuple[int, list[dict]]]] = {}
    for s, parts in zip(slots, parts_per_slot):
        by_msg.setdefault(s.msg_i, []).append((s.part_i, parts))
    for mi, items in by_msg.items():
        repl = dict(items)
        new = []
        for pi, p in enumerate(out[mi]["content"]):
            new.extend(repl[pi] if pi in repl else [p])
        out[mi] = {**out[mi], "content": new}
    return out
