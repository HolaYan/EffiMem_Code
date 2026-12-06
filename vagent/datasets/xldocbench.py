"""XL-DocBench (P1, UNVERIFIED: the HF viewer is broken, so field names are parsed defensively;
confirm on the real files and replace `score` with the official scorer once available).

Splits: documents (doc metadata + file), single_doc, cross_doc. Documents can reach ~2000 pages,
so NoOp will hit context overflow; that is recorded, not truncated (docs/agent-runtime-architecture.md §5.6).
"""
from __future__ import annotations

import re
from pathlib import Path

from vagent.core.prompts import DOC_AGENT
from vagent.datasets.base import DatasetAdapter, Sample, ScoreContext, read_json_any
from vagent.envs.doc_env import DocEnv, DocStore
from vagent.datasets.slidevqa import em_f1


def _first(d: dict, *keys, default=None):
    for k in keys:
        cur = d
        ok = True
        for part in k.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return default


class XLDocBenchAdapter(DatasetAdapter):
    name = "xldocbench"
    kind = "doc"
    verified = False

    def __init__(self, cfg, run_cfg):
        super().__init__(cfg, run_cfg)
        self.root = Path(cfg["root"])
        self.store = DocStore(cfg.get("docs_cache", self.root / "_render_cache"), dpi=cfg.get("dpi", 144),
                              crop_dpi=cfg.get("crop_dpi", 288))
        self._doc_files: dict[str, Path] | None = None
        self._pages: dict[str, int] = {}

    def _docs(self) -> dict[str, Path]:
        # built into a local first: make_env runs concurrently, and a partially filled
        # shared dict makes existing docs look missing
        if self._doc_files is None:
            files: dict[str, Path] = {}
            meta = self.cfg.get("documents_file")
            if meta:
                for r in read_json_any(self.root / meta):
                    did = str(_first(r, "doc_id", "id", "document_id"))
                    fn = _first(r, "file", "file_name", "path", "pdf_path", default=f"{did}.pdf")
                    files[did] = self.root / self.cfg.get("documents_dir", "documents") / fn
            for p in (self.root / self.cfg.get("documents_dir", "documents")).glob("*.pdf"):
                files.setdefault(p.stem, p)
                files.setdefault(p.name, p)
            self._doc_files = files
        return self._doc_files

    def load_all(self):
        rows = read_json_any(self.root / self.cfg["questions_file"])
        out = [Sample(id=str(_first(r, "question_id", "id", "qid", default=i)), data=r) for i, r in enumerate(rows)]
        if self.cfg.get("require_documents", False):
            # 2026-10-18: some source PDFs cannot be fetched (anti-bot hosts, removed files); keep only questions
            # whose every document is on disk, so a shuffled subset is not filled with FileNotFoundError episodes
            files = self._docs()
            ok = [x for x in out if all(d in files and files[d].exists() for d in self._doc_ids(x.data))]
            self.n_dropped_missing_docs = len(out) - len(ok)
            out = ok
        return out

    def _doc_ids(self, r: dict) -> list[str]:
        ids = _first(r, "doc_ids", "document_ids", "metadata.doc_ids")
        if ids is None:
            one = _first(r, "doc_id", "document_id", "metadata.doc_id", "document.document_id")
            ids = [one] if one is not None else []
        if not ids:
            # official release: cross_doc rows carry all context docs as documents[{document_id,...}]
            docs = r.get("documents")
            if isinstance(docs, list):
                ids = [d.get("document_id") or d.get("doc_id") for d in docs if isinstance(d, dict)]
                ids = [i for i in ids if i]
        if not ids:
            ev = _first(r, "metadata.evidence", "evidence", default=[]) or []
            ids = list(dict.fromkeys(str(e.get("doc_id")) for e in ev if isinstance(e, dict) and e.get("doc_id")))
        return [str(i) for i in ids]

    def make_env(self, sample, episode_id, registry, media_dir):
        r = sample.data
        files = self._docs()
        docs = []
        for did in self._doc_ids(r):
            if did not in files:
                raise FileNotFoundError(f"XL-DocBench doc {did} not found under {self.root}")
            docs.append(self.store.open_pdf(files[did], doc_id=did))
        q = _first(r, "question", "question_text", "query")
        # same agent tools as MMLongBench-Doc (page views, text search, crop) so the two are comparable
        env = DocEnv(episode_id, registry, media_dir, docs, q, pages_per_view=self.cfg.get("pages_per_view", 4),
                     search_top_k=self.cfg.get("search_top_k", 5), enable_search=self.cfg.get("enable_search"),
                     enable_crop=self.cfg.get("enable_crop", True),
                     crop_guard=self.cfg.get("crop_guard", 0))
        env.system_prompt = self.cfg.get("system_prompt", DOC_AGENT)
        self._pages[sample.id] = sum(d.n_pages for d in docs)
        env.info.update({"sample_id": sample.id, "dataset": self.name, "n_pages": self._pages[sample.id],
                         "n_docs": len(docs)})
        return env

    def cluster_of(self, sample):
        return "+".join(sorted(self._doc_ids(sample.data))) or str(sample.id)

    def length_of(self, sample):
        return self._pages.get(sample.id)

    @staticmethod
    def _gold(r: dict):
        a = _first(r, "answer")
        if isinstance(a, dict):
            return _first(a, "value", "answer", "text"), _first(a, "format", "type", default="str")
        return a, _first(r, "answer_format", "answer_type", default="str")

    def _official(self):
        """The released scorer (<root>/evaluate.py): relaxed accuracy by answer format, token F1, ANLS."""
        import importlib.util
        import sys
        p = self.root / "evaluate.py"
        if not p.exists():
            return None
        name = "xldocbench_official_eval"
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # dataclasses in evaluate.py look their module up in sys.modules
        spec.loader.exec_module(mod)
        return mod

    def score(self, episodes, ctx: ScoreContext):
        ev = self._official()
        if ev is not None:  # X1: official per-question scoring (same functions evaluate.py's evaluate() uses)
            acc, f1, anls = [], [], []
            for e in episodes:
                row = ctx.samples[e["sample_id"]].data
                pred = "" if e.get("prediction") is None else str(e["prediction"])
                if e.get("terminated_by") == "context_overflow":
                    pred = "CONTEXT_OVERFLOW"  # what the official script records for overflowed questions
                gold, fmt = ev.gold_answer(row), ev.answer_format(row)
                a, f, n = ev.accuracy_score(pred, gold, fmt), ev.token_f1_score(pred, gold), ev.anls_score(pred, gold)
                e["score"], e["token_f1"], e["anls"] = float(a), float(f), float(n)
                acc.append(a); f1.append(f); anls.append(n)
            k = max(len(acc), 1)
            return {"acc": sum(acc) / k, "token_f1": sum(f1) / k, "anls": sum(anls) / k, "n": len(acc),
                    "scorer": "official evaluate.py"}
        return self._score_provisional(episodes, ctx)

    def _score_provisional(self, episodes, ctx: ScoreContext):
        """Fallback when evaluate.py is absent: numeric tolerance, EM/F1 for strings, set-EM for lists."""
        scores = []
        for ep in episodes:
            gold, fmt = self._gold(ctx.samples[ep["sample_id"]].data)
            pred = str(ep.get("prediction") or "")
            s = _provisional(pred, gold, str(fmt).lower())
            ep["score"] = s
            scores.append(s)
        return {"acc_provisional": sum(scores) / len(scores) if scores else 0.0, "n": len(scores),
                "note": "provisional scorer; replace with official verification rules"}


def _num(s):
    m = re.search(r"-?\d[\d,]*\.?\d*", str(s))
    return float(m.group(0).replace(",", "")) if m else None


def _provisional(pred: str, gold, fmt: str) -> float:
    if gold is None:
        return 0.0
    if isinstance(gold, list) or fmt.startswith("list"):
        g = gold if isinstance(gold, list) else [gold]
        p = [x.strip() for x in re.split(r"[,;\n]", pred.strip("[]")) if x.strip()]
        return float(sorted(map(str.lower, map(str, g))) == sorted(x.strip("'\"").lower() for x in p))
    if fmt in ("int", "float", "number", "numeric") or isinstance(gold, (int, float)):
        gp, pp = _num(gold), _num(pred)
        return float(gp is not None and pp is not None and abs(gp - pp) <= 1e-2 * max(1.0, abs(gp)))
    return em_f1(pred, str(gold))[0]
