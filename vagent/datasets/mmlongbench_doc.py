"""MMLongBench-Doc (P0). Data: <root>/data/samples.json + <root>/data/documents/*.pdf.
Scoring = the official pipeline (vendored via third_party): LLM answer extraction with the
official prompt, then eval_score / eval_acc_and_f1."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from vagent.core.prompts import DOC_AGENT
from vagent.datasets.base import DatasetAdapter, Sample, ScoreContext
from vagent.envs.doc_env import DocEnv, DocStore


class MMLongBenchDocAdapter(DatasetAdapter):
    name = "mmlongbench_doc"
    kind = "doc"
    verified = False  # flip after W1 alignment on the server

    def __init__(self, cfg, run_cfg):
        super().__init__(cfg, run_cfg)
        self.root = Path(cfg["root"])
        self.store = DocStore(cfg.get("docs_cache", self.root / "_render_cache"), dpi=cfg.get("dpi", 144),
                              crop_dpi=cfg.get("crop_dpi", 288))
        self._pages: dict[str, int] = {}

    def load_all(self) -> list[Sample]:
        samples = json.load(open(self.root / self.cfg.get("samples_file", "samples.json")))
        return [Sample(id=f"{i:04d}", data=s) for i, s in enumerate(samples)]

    def make_env(self, sample, episode_id, registry, media_dir):
        s = sample.data
        doc = self.store.open_pdf(self.root / self.cfg.get("documents_dir", "documents") / s["doc_id"], doc_id=s["doc_id"])
        self._pages[sample.id] = doc.n_pages
        env = DocEnv(episode_id, registry, media_dir, [doc], s["question"],
                     pages_per_view=self.cfg.get("pages_per_view", 4), search_top_k=self.cfg.get("search_top_k", 5),
                     enable_search=self.cfg.get("enable_search", True), enable_crop=self.cfg.get("enable_crop", True),
                     crop_guard=self.cfg.get("crop_guard", 0))
        env.system_prompt = self.cfg.get("system_prompt", DOC_AGENT)
        env.info.update({"sample_id": sample.id, "dataset": self.name, "n_pages": doc.n_pages,
                         "evidence_pages": s.get("evidence_pages")})
        return env

    def cluster_of(self, sample):
        return str(sample.data["doc_id"])

    def length_of(self, sample):
        return self._pages.get(sample.id)

    def score(self, episodes: list[dict], ctx: ScoreContext) -> dict:
        from vagent.eval.extractor import Extractor
        from vagent.eval.third_party import mmlb

        ns = mmlb()
        ext_cfg = self.cfg.get("extractor", {"mode": "proxy"})
        extractor = Extractor(ext_cfg, ctx.proxy, ctx.recorder) if ext_cfg.get("mode") != "none" else None
        rows = []
        for ep in episodes:
            s = ctx.samples[ep["sample_id"]].data
            response = ep.get("prediction")
            response = "" if response is None else str(response)
            if extractor is not None:
                raw = extractor.chat([{"role": "user", "content": ns.extractor_prompt},
                                      {"role": "assistant", "content": "\n\nQuestion:{}\nAnalysis:{}\n".format(s["question"], response)}])
                try:  # official parsing
                    pred = raw.split("Answer format:")[0].split("Extracted answer:")[1].strip()
                except Exception:
                    pred = "Failed to extract"
                ep["extracted_res"] = raw
            else:
                pred = response.strip()
            try:
                sc = float(ns.score.eval_score(s["answer"], pred, s["answer_format"]))
            except Exception:
                sc = 0.0
            # raw: the official scorer on the agent's own answer, no extractor; no answer = 0.
            # (The extractor can turn an empty prediction into "Not answerable" and score it.)
            if extractor is None:
                sc_raw = sc if response.strip() else 0.0
            else:
                try:
                    sc_raw = float(ns.score.eval_score(s["answer"], response.strip(), s["answer_format"])) \
                        if response.strip() else 0.0
                except Exception:
                    sc_raw = 0.0
            ep["pred"], ep["score"], ep["score_raw"] = pred, sc, sc_raw
            rows.append({**s, "pred": pred, "score": sc, "score_raw": sc_raw, "pred_raw": response.strip()})
        acc, f1 = ns.score.eval_acc_and_f1(rows)
        as_raw = lambda rs: [{**r, "score": r["score_raw"], "pred": r["pred_raw"]} for r in rs]
        acc_raw, f1_raw = ns.score.eval_acc_and_f1(as_raw(rows))
        out = {"acc": acc, "f1": f1, "n": len(rows), "extractor": ext_cfg.get("mode", "proxy"),
               "acc_raw": acc_raw, "f1_raw": f1_raw}
        ev = lambda r: eval(r["evidence_pages"]) if isinstance(r["evidence_pages"], str) else r["evidence_pages"]
        groups = defaultdict(list)
        for r in rows:  # same (overlapping) groups as the official show_results()
            if len(ev(r)) == 1:
                groups["single_page"].append(r)
            if len(ev(r)) != 1 and r["answer"] != "Not answerable":
                groups["cross_page"].append(r)
            if r["answer"] == "Not answerable":
                groups["unanswerable"].append(r)
        for g, rs in groups.items():
            out[f"acc_{g}"] = ns.score.eval_acc_and_f1(rs)[0]
            out[f"acc_raw_{g}"] = ns.score.eval_acc_and_f1(as_raw(rs))[0]
            out[f"n_{g}"] = len(rs)
        return out
