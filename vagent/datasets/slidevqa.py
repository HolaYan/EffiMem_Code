"""SlideVQA (P1, UNVERIFIED against the official release layout; adjust keys in the dataset yaml).

Expected: annotations jsonl/json with deck_name, question, answer, (evidence_pages, qa_id) and
images under <images_root>/<deck_name>/ (sorted by slide number). Metrics: EM / F1 (SQuAD-style).
search_text is only enabled if an OCR json {deck_name: [page_text, ...]} is provided.
"""
from __future__ import annotations

import json
import re
import string
from collections import Counter
from pathlib import Path

from vagent.core.prompts import DOC_AGENT, DOC_AGENT_ANSWERABLE
from vagent.datasets.base import DatasetAdapter, Sample, ScoreContext, read_json_any
from vagent.envs.doc_env import DocEnv, DocStore


def _norm(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_f1(pred: str, gold: str) -> tuple[float, float]:
    p, g = _norm(pred), _norm(gold)
    em = float(p == g)
    pt, gt = p.split(), g.split()
    common = Counter(pt) & Counter(gt)
    ns = sum(common.values())
    if ns == 0:
        return em, 0.0
    prec, rec = ns / len(pt), ns / len(gt)
    return em, 2 * prec * rec / (prec + rec)


def _slide_key(p: Path):
    nums = re.findall(r"\d+", p.stem)
    return (int(nums[0]) if nums else 0, p.name)


class SlideVQAAdapter(DatasetAdapter):
    name = "slidevqa"
    kind = "doc"
    verified = False

    def __init__(self, cfg, run_cfg):
        super().__init__(cfg, run_cfg)
        self.keys = {"deck": "deck_name", "question": "question", "answer": "answer", "id": "qa_id",
                     "evidence": "evidence_pages", **cfg.get("keys", {})}
        self.ocr = json.load(open(cfg["ocr_file"])) if cfg.get("ocr_file") else {}

    def load_all(self):
        rows = read_json_any(self.cfg["annotations"])
        k = self.keys
        return [Sample(id=str(r.get(k["id"], i)), data=r) for i, r in enumerate(rows)]

    def make_env(self, sample, episode_id, registry, media_dir):
        k, r = self.keys, sample.data
        deck = r[k["deck"]]
        imgs = sorted([p for p in (Path(self.cfg["images_root"]) / deck).iterdir()
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png")], key=_slide_key)
        doc = DocStore.from_images(deck, imgs, texts=self.ocr.get(deck))
        # SlideVQA has no unanswerable questions: do not offer "Not answerable" (S4)
        na = self.cfg.get("allow_unanswerable", False)
        env = DocEnv(episode_id, registry, media_dir, [doc], r[k["question"]],
                     pages_per_view=self.cfg.get("pages_per_view", 4), enable_crop=self.cfg.get("enable_crop", True),
                     allow_unanswerable=na)
        env.system_prompt = self.cfg.get("system_prompt", DOC_AGENT if na else DOC_AGENT_ANSWERABLE)
        env.info.update({"sample_id": sample.id, "dataset": self.name, "n_pages": doc.n_pages,
                         "evidence_pages": r.get(k["evidence"])})
        return env

    def cluster_of(self, sample):
        return str(sample.data.get(self.keys["deck"], sample.id))

    def length_of(self, sample):
        return None

    def score(self, episodes, ctx: ScoreContext):
        k = self.keys
        ems, f1s, cover = [], [], []
        for ep in episodes:
            r = ctx.samples[ep["sample_id"]].data
            em, f1 = em_f1(ep.get("prediction") or "", r[k["answer"]])
            ep["score"], ep["f1"] = em, f1
            ems.append(em)
            f1s.append(f1)
            ev = r.get(k["evidence"]) or []
            if ev:
                viewed = {p for _, p in (ep.get("extra", {}).get("viewed_pages") or [])}
                cover.append(len(viewed & set(ev)) / len(ev))
        n = len(ems)
        return {"em": sum(ems) / n if n else 0.0, "f1": sum(f1s) / n if n else 0.0, "n": n,
                "evidence_coverage": sum(cover) / len(cover) if cover else None,
                "note": "EM/F1 only; Joint EM/F1 needs evidence selection output (not produced by the agent)"}
