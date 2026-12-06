"""DatasetAdapter interface (docs/agent-runtime-architecture.md §5.1)."""
from __future__ import annotations

import json
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vagent.envs.base import Env


@dataclass
class Sample:
    id: str
    data: dict = field(default_factory=dict)


class DatasetAdapter(ABC):
    name = "base"
    kind = "doc"  # doc | app
    verified = False  # True once validated against real data + published numbers on the server

    def __init__(self, cfg: dict, run_cfg: dict):
        self.cfg = cfg
        self.run_cfg = run_cfg

    # ---- data --------------------------------------------------------------------------------
    @abstractmethod
    def load_all(self) -> list[Sample]: ...

    def cluster_of(self, sample: Sample) -> str:
        """The resampling unit a sample belongs to (samples of one cluster are correlated): AndroTMem
        base task, MMLB document, SlideVQA deck, XL document set. Default: the sample itself."""
        return str(sample.id)

    def clusters_in_runs(self, run_dirs: list) -> set[str]:
        """Clusters of every sample that appears in the given run directories (their episodes/)."""
        ids: set[str] = set()
        for d in run_dirs or []:
            for p in Path(d).glob("episodes/*.json"):
                try:
                    ids.add(str(json.load(open(p))["sample_id"]))
                except Exception:
                    pass
        return {self.cluster_of(s) for s in self.load_all() if str(s.id) in ids}

    def load(self, subset: dict | None = None) -> list[Sample]:
        samples = self.load_all()
        subset = subset or {}
        if subset.get("exclude_clusters_of"):
            # held-out confirmation set: drop every task / document already used in these (development)
            # runs, so confirmation shares no cluster with what configs were chosen on
            used = self.clusters_in_runs(subset["exclude_clusters_of"])
            samples = [s for s in samples if self.cluster_of(s) not in used]
        ids = subset.get("ids")
        if subset.get("split"):
            # fixed split file (experiments/make_splits.py): subset.part = dev | test | train
            ids = json.load(open(subset["split"]))["parts"][subset.get("part", "test")]
        if ids:
            want = [str(i) for i in ids]
            by = {s.id: s for s in samples}
            return [by[i] for i in want if i in by]
        if subset.get("shuffle"):
            random.Random(subset.get("seed", 0)).shuffle(samples)
        lim = subset.get("limit")
        return samples[:lim] if lim else samples

    # ---- episode -----------------------------------------------------------------------------
    @abstractmethod
    def make_env(self, sample: Sample, episode_id: str, registry, media_dir: Path) -> Env: ...

    def max_steps(self, sample: Sample, default: int) -> int:
        return default

    def length_of(self, sample: Sample) -> int | None:
        """Doc pages / gold trajectory length, for accuracy-vs-length analysis."""
        return None

    # ---- scoring -----------------------------------------------------------------------------
    @abstractmethod
    def score(self, episodes: list[dict], ctx: "ScoreContext") -> dict:
        """Return dataset metrics; may set ep['score'] (and ep['step_scores']) on each episode dict."""


@dataclass
class ScoreContext:
    run_dir: Path
    recorder: Any
    proxy: Any = None  # EgressProxy (for LLM-based answer extraction through the proxy)
    samples: dict[str, Sample] = field(default_factory=dict)


def read_json_any(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    txt = path.read_text()
    if path.suffix == ".jsonl" or (txt.lstrip().startswith("{") and "\n{" in txt):
        return [json.loads(l) for l in txt.splitlines() if l.strip()]
    obj = json.loads(txt)
    if isinstance(obj, dict):
        for k in ("data", "samples", "questions", "items"):
            if isinstance(obj.get(k), list):
                return obj[k]
        return [obj]
    return obj
