"""Paired comparison of runs against a reference (NoOp): accuracy CIs, non-inferiority, memory savings.

    python -m vagent.profiling.compare --ref runs/<noop> [runs/<noop2>] --cand runs/<a> runs/<b> ...
                                       [--delta 0.02] [--out analysis/<dir>] [--boot 2000]

What it answers:
  * accuracy difference cand - ref on the units both runs contain (AndroTMem: gold steps; doc tasks:
    questions), with a 95% CI from a CLUSTER bootstrap. Clusters are what makes units correlated:
    AndroTMem = base task (variants _01/_02 share the UUID prefix of the task id), MMLB = document,
    SlideVQA = deck, XL-DocBench = document set. Resampling steps or episodes instead gives CIs that
    are far too narrow (design effect ~6 on AndroTMem).
  * non-inferiority at margin delta: lower CI bound > -delta.
  * noise floor: with two reference runs (same config twice), ref2 - ref1 and its CI. A delta below
    the noise floor's CI half-width cannot be resolved.
  * memory: per-call memory tokens (hist_* + memory_injected), logical / computed prompt tokens,
    per-episode peak, and the saving relative to the reference.
  * breakdowns: AndroTMem by gold action type (positive control: `text` steps depend on history), by
    position in the task, by dependency distance (step - farthest linked source step: none / 1-3 / 4-10
    / >10, from gold extra_info.links) and by dependency relation; doc tasks by evidence type.

Outputs (to --out): compare.csv (one row per candidate), groups.csv, compare.md, pareto.png.
Only reads run directories and the dataset files named in each run's manifest; writes nothing into
run dirs except a cache of AndroTMem gold step types (gold_step_types.json).
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vagent.config import REPO_ROOT

HIST_COLS = ("seg_tokens.hist_image", "seg_tokens.hist_text_obs", "seg_tokens.hist_action",
             "seg_tokens.hist_reasoning", "seg_tokens.hist_tool_result", "seg_tokens.memory_injected")
BOOT = 2000


# ---------------------------------------------------------------------------------------------
# loading a run into units
@dataclass
class Run:
    path: Path
    name: str
    dataset: str
    policy: str
    metric: str                                   # what a unit score means (ams / acc_raw / em / ...)
    units: dict[str, float] = field(default_factory=dict)       # unit id -> score in [0, 1]
    cluster: dict[str, str] = field(default_factory=dict)       # unit id -> cluster id
    groups: dict[str, dict[str, str]] = field(default_factory=dict)  # dimension -> unit id -> group
    memory: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _resolve(p: str | None) -> Path | None:
    if not p:
        return None
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


def _episodes(run_dir: Path) -> list[dict]:
    out = []
    for p in sorted((run_dir / "episodes").glob("*.json")):
        try:
            out.append(json.load(open(p)))
        except Exception:
            pass
    return out


def _jsonl(path: Path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _doc_clusters(dataset: str, ds_cfg: dict, sample_ids: set[str]) -> dict[str, str]:
    """sample id -> cluster (document / deck / document set), looked up in the dataset files."""
    out: dict[str, str] = {}
    try:
        if dataset == "mmlongbench_doc":
            root = _resolve(ds_cfg.get("root"))
            samples = json.load(open(root / ds_cfg.get("samples_file", "samples.json")))
            for i, s in enumerate(samples):
                sid = f"{i:04d}"
                if sid in sample_ids:
                    out[sid] = s["doc_id"]
        elif dataset == "slidevqa":
            keys = {"deck": "deck_name", "id": "qa_id", **(ds_cfg.get("keys") or {})}
            for r in _jsonl(_resolve(ds_cfg["annotations"])):
                sid = str(r.get(keys["id"]))
                if sid in sample_ids:
                    out[sid] = r[keys["deck"]]
        elif dataset == "longdocurl":
            root = _resolve(ds_cfg.get("root"))
            for r in _jsonl(root / ds_cfg.get("samples_file", "LongDocURL_public_with_subtask_category.jsonl")):
                sid = str(r.get("question_id"))
                if sid in sample_ids:
                    out[sid] = str(r["doc_no"])
        elif dataset == "xldocbench":
            for r in _jsonl(_resolve(ds_cfg.get("root")) / ds_cfg["questions_file"]):
                sid = str(r.get("question_id"))
                if sid in sample_ids:
                    if isinstance(r.get("document"), dict):
                        out[sid] = r["document"]["document_id"]
                    else:
                        out[sid] = "+".join(sorted(d["document_id"] for d in r.get("documents") or []))
    except Exception as e:  # missing dataset files: fall back to one cluster per question
        out["__error__"] = repr(e)[:200]
    return out


def _androtmem_gold_types(run_dir: Path, gt_file: Path | None, task_ids: set[str]) -> dict[str, dict[str, str]]:
    """task id -> {step id -> normalized gold action type}; streamed from the GT file, cached in the run dir."""
    cache = run_dir / "gold_step_types.json"
    if cache.exists():
        got = json.load(open(cache))
        if task_ids <= set(got):
            return got
    if gt_file is None or not gt_file.exists():
        return {}
    from vagent.eval.third_party import androtmem
    norm = androtmem().scorer.normalize_action_type
    out: dict[str, dict[str, str]] = {}
    for t in _jsonl(gt_file):  # streamed: the full GT is ~2 GB
        tid = str(t.get("task_id"))
        if tid in task_ids:
            out[tid] = {str(st["step_index"]): norm((st.get("actionForm") or {}).get("action", "") or "")
                        for st in t.get("steps", [])}
            if len(out) == len(task_ids):
                break
    try:
        with open(cache, "w") as f:
            json.dump(out, f)
    except OSError:
        pass
    return out


def _androtmem_gold_links(run_dir: Path, gt_file: Path | None, task_ids: set[str]) -> dict[str, dict[str, list]]:
    """task id -> {step id -> [[source POSITION, relation, is_critical], ...]} from extra_info.links; cached.

    Step ids are step_index values (UUIDs in the real GT); sources are resolved to 0-based gold step
    positions through the task's step_index map, and only earlier steps are kept."""
    from vagent.memory.history_images import resolve_link_source
    cache = run_dir / "gold_step_links_v2.json"  # v1 parsed digits out of UUID sources
    if cache.exists():
        got = json.load(open(cache))
        if task_ids <= set(got):
            return got
    if gt_file is None or not gt_file.exists():
        return {}
    out: dict[str, dict[str, list]] = {}
    for t in _jsonl(gt_file):
        tid = str(t.get("task_id"))
        if tid in task_ids:
            steps = {}
            gsteps = [s for s in t.get("steps", []) if s.get("step_index") is not None]
            index_of = {str(s["step_index"]): i for i, s in enumerate(gsteps)}
            for cur, st in enumerate(gsteps):
                links = []
                for ln in ((st.get("extra_info") or {}).get("links") or []):
                    src = resolve_link_source(ln, index_of)
                    if src is not None and src < cur:
                        links.append([src, str(ln.get("relation") or "?") if isinstance(ln, dict) else "?",
                                      bool(ln.get("is_critical")) if isinstance(ln, dict) else False])
                steps[str(st["step_index"])] = links
            out[tid] = steps
            if len(out) == len(task_ids):
                break
    try:
        with open(cache, "w") as f:
            json.dump(out, f)
    except OSError:
        pass
    return out


def dep_distance_group(step: int, links: list) -> str:
    """Bucket of the FARTHEST dependency of a step (what a recency window loses first)."""
    if not links:
        return "none"
    d = step - min(l[0] for l in links)
    return "1-3" if d <= 3 else ("4-10" if d <= 10 else ">10")


def dep_relation_group(links: list) -> str:
    if not links:
        return "none"
    rel = {l[1] for l in links}
    return rel.pop() if len(rel) == 1 else "mixed"


def _memory_metrics(run_dir: Path) -> dict:
    out: dict = {}
    pq = run_dir / "calls.parquet"
    if pq.exists():
        import pandas as pd
        c = pd.read_parquet(pq)
        if "usage_id" in c:
            # task cost: every call made to RUN the task - agent plus auxiliary calls (summarizer /
            # condenser, ...), not the scorer's answer extraction (eval_*). Per-call memory stays agent-only.
            aux = c[(c["usage_id"] != "agent") & ~c["usage_id"].astype(str).str.startswith("eval")
                    & c["prompt_tokens"].notna()]
            out["aux_calls"] = int(len(aux))
            out["aux_computed_M"] = float((aux["computed_prompt_tokens"].fillna(aux["prompt_tokens"])
                                           if "computed_prompt_tokens" in aux else aux["prompt_tokens"]).sum() / 1e6)
            c = c[c["usage_id"] == "agent"]
        c = c[c["prompt_tokens"].notna()]
        cols = [k for k in HIST_COLS if k in c]
        mem = c[cols].sum(axis=1) if cols else None
        out["n_calls"] = int(len(c))
        out["logical_M"] = float(c["prompt_tokens"].sum() / 1e6)
        if "computed_prompt_tokens" in c:
            out["computed_M"] = float(c["computed_prompt_tokens"].fillna(c["prompt_tokens"]).sum() / 1e6)
            out["task_computed_M"] = out["computed_M"] + out.get("aux_computed_M", 0.0)
        if "seg_tokens.hist_image" in c and len(c):  # average ACTIVE history-image tokens (not the budget)
            out["hist_img_per_call"] = float(c["seg_tokens.hist_image"].fillna(0).mean())
        if mem is not None and len(c):
            out["memory_M"] = float(mem.sum() / 1e6)
            out["memory_per_call"] = float(mem.mean())
            out["memory_share"] = float(mem.sum() / max(c["prompt_tokens"].sum(), 1))
            out["ep_peak_prompt_p50"] = float(c.groupby("episode_id")["prompt_tokens"].max().median())
    s = run_dir / "summary.json"
    if s.exists():
        try:
            summ = json.load(open(s))
            cache = summ.get("cache") or {}
            out["rewrite_share"] = (cache.get("computed_share") or {}).get("rewrite")
            out["eviction_share"] = (cache.get("computed_share") or {}).get("eviction")
            srv = (summ.get("kv") or {}).get("server") or {}
            out["kv_usage_max"] = srv.get("kv_usage_max")
            out["prefill_time_s"] = srv.get("prefill_time_s")
            out["decode_time_s"] = srv.get("decode_time_s")
            out["preemptions"] = srv.get("preemptions")
        except Exception:
            pass
    return out


def load_run(run_dir: str | Path, level: str = "step", score_key: str = "score") -> Run:
    """level (AndroTMem only): "step" = one unit per gold step (AMS); "task" = one unit per task, scored by
    task completion (TCR: every required critical step correct). score_key picks the episode field at task
    level: "score" = the run's primary protocol (first_finish since 2026-10-26), "score_official" /
    "score_first_finish" = that rule explicitly (vagent/eval/androtmem_tcr.py). Doc datasets: a unit is a
    question either way."""
    run_dir = Path(run_dir)
    manifest = json.load(open(run_dir / "manifest.json")) if (run_dir / "manifest.json").exists() else {}
    scores = json.load(open(run_dir / "scores.json")) if (run_dir / "scores.json").exists() else {}
    eps = _episodes(run_dir)
    dataset = scores.get("dataset") or (eps[0].get("dataset") if eps else "?")
    ds_cfg = manifest.get("dataset") or {}
    policy = (manifest.get("run") or {}).get("policy") or (eps[0].get("policy") if eps else "?")
    r = Run(run_dir, run_dir.name, dataset, policy, "")

    if dataset == "androtmem" and level == "task":
        r.metric = "tcr" if score_key == "score" else f"tcr ({score_key.removeprefix('score_')})"
        if score_key != "score" and not any(score_key in e for e in eps):
            raise ValueError(f"{run_dir.name}: no episode has {score_key!r}; re-score it with "
                             f"python -m vagent.eval.androtmem_tcr")
        for e in eps:
            tid = str(e.get("extra", {}).get("task_id") or e["sample_id"])
            if e.get(score_key) is None:
                continue
            r.units[tid] = float(e[score_key])
            r.cluster[tid] = tid.split("__")[0]
    elif dataset == "androtmem":
        r.metric = "ams"
        tids = {str(e.get("extra", {}).get("task_id") or e["sample_id"]) for e in eps}
        gold = _androtmem_gold_types(run_dir, _resolve(ds_cfg.get("gt_file")), tids)
        if not gold:
            r.notes.append("gold step types unavailable (GT file not found): no action-type breakdown")
        glinks = _androtmem_gold_links(run_dir, _resolve(ds_cfg.get("gt_file")), tids)
        dist, rel = {}, {}
        types, pos = {}, {}
        for e in eps:
            tid = str(e.get("extra", {}).get("task_id") or e["sample_id"])
            base = tid.split("__")[0]  # variants _01/_02 of one task share this UUID
            ss = e.get("step_scores") or {}
            n = len(ss)
            for i, (sid, v) in enumerate(ss.items()):  # insertion order = gold step order
                u = f"{tid}#{sid}"
                r.units[u] = float(v or 0)
                r.cluster[u] = base
                pos[u] = f"q{min(int(5 * i / max(n, 1)), 4) + 1}"
                if tid in gold and sid in gold[tid]:
                    types[u] = gold[tid][sid]
                if tid in glinks and sid in glinks[tid]:
                    dist[u] = dep_distance_group(i, glinks[tid][sid])
                    rel[u] = dep_relation_group(glinks[tid][sid])
        r.groups["position"] = pos
        if types:
            r.groups["gold_type"] = types
        if dist:
            r.groups["dep_distance"] = dist
            r.groups["dep_relation"] = rel
    else:
        # 2026-10-21: the official score (LLM answer extraction, then the official scorer) is the primary metric;
        # COMPARE_RAW=1 gives the earlier raw-answer score (official scorer on the agent's own answer)
        raw = os.environ.get("COMPARE_RAW") == "1" and any("score_raw" in e for e in eps)
        r.metric = {"slidevqa": "em", "xldocbench": "acc"}.get(dataset, "acc_raw" if raw else "acc")
        sids = {str(e["sample_id"]) for e in eps}
        clusters = _doc_clusters(dataset, ds_cfg, sids)
        if "__error__" in clusters:
            r.notes.append(f"cluster lookup failed ({clusters.pop('__error__')}): one cluster per question")
        ev = {}
        for e in eps:
            u = str(e["sample_id"])
            r.units[u] = float((e.get("score_raw") if raw else e.get("score")) or 0)
            r.cluster[u] = clusters.get(u, u)
            pages = (e.get("extra") or {}).get("evidence_pages")
            if isinstance(pages, str):
                try:
                    pages = json.loads(pages)
                except Exception:
                    pages = None
            if isinstance(pages, list):
                ev[u] = "no_evidence" if not pages else ("single_page" if len(pages) == 1 else "multi_page")
        if ev:
            r.groups["evidence"] = ev
    r.memory = _memory_metrics(run_dir)
    return r


# ---------------------------------------------------------------------------------------------
# statistics
def _cluster_arrays(units: list[str], cluster: dict[str, str], a: dict[str, float], b: dict[str, float] | None):
    """Per-cluster sums of a (and b) and unit counts, for a ratio-of-sums bootstrap."""
    idx: dict[str, int] = {}
    sa, sb, n = [], [], []
    for u in units:
        c = cluster.get(u, u)
        if c not in idx:
            idx[c] = len(sa)
            sa.append(0.0); sb.append(0.0); n.append(0)
        k = idx[c]
        sa[k] += a[u]
        if b is not None:
            sb[k] += b[u]
        n[k] += 1
    return np.array(sa), np.array(sb), np.array(n, float)


def accuracy_ci(units: list[str], cluster: dict[str, str], score: dict[str, float],
                n_boot: int = BOOT, seed: int = 0) -> dict:
    sa, _, n = _cluster_arrays(units, cluster, score, None)
    if n.sum() == 0:
        return {"value": None, "ci95": None, "n_units": 0, "n_clusters": 0}
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(n), size=(n_boot, len(n)))
    boots = sa[ix].sum(1) / n[ix].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"value": float(sa.sum() / n.sum()), "ci95": [float(lo), float(hi)],
            "n_units": int(n.sum()), "n_clusters": int(len(n))}


def paired_diff(units: list[str], cluster: dict[str, str], ref: dict[str, float], cand: dict[str, float],
                n_boot: int = BOOT, seed: int = 0) -> dict:
    """cand - ref on the same units; 95% CI by resampling clusters."""
    sr, sc, n = _cluster_arrays(units, cluster, ref, cand)
    if n.sum() == 0:
        return {"diff": None, "ci95": None, "n_units": 0, "n_clusters": 0}
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(n), size=(n_boot, len(n)))
    boots = (sc[ix].sum(1) - sr[ix].sum(1)) / n[ix].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    r = np.array([ref[u] for u in units]); c = np.array([cand[u] for u in units])
    return {"diff": float((sc.sum() - sr.sum()) / n.sum()), "ci95": [float(lo), float(hi)],
            "ref": float(sr.sum() / n.sum()), "cand": float(sc.sum() / n.sum()),
            "n_units": int(n.sum()), "n_clusters": int(len(n)),
            # discordant units: only these carry information about the difference
            "cand_better": int((c > r).sum()), "ref_better": int((c < r).sum())}


def verdict(d: dict, delta: float) -> str:
    if d.get("ci95") is None:
        return "n/a"
    lo, hi = d["ci95"]
    if lo > 0:
        return "better"
    if hi < 0 and lo < -delta:
        return "worse"
    if lo > -delta:
        return "non-inferior"
    return "inconclusive"


# ---------------------------------------------------------------------------------------------
def compare(ref_dirs: list[str], cand_dirs: list[str], delta: float = 0.02, n_boot: int = BOOT,
            level: str = "step", score_key: str = "score") -> dict:
    refs = [load_run(d, level, score_key) for d in ref_dirs]
    cands = [load_run(d, level, score_key) for d in cand_dirs]
    ref = refs[0]
    for r in refs[1:] + cands:
        if r.dataset != ref.dataset:
            raise ValueError(f"{r.name} is {r.dataset}, reference is {ref.dataset}")
        if r.metric != ref.metric:
            ref.notes.append(f"metric mismatch: {r.name} uses {r.metric}, reference {ref.metric}")
    out: dict = {"dataset": ref.dataset, "metric": ref.metric, "delta": delta, "reference": ref.name,
                 "runs": {}, "noise": None, "comparisons": [], "groups": [], "notes": []}
    for r in refs + cands:
        out["runs"][r.name] = {"policy": r.policy, "n_units": len(r.units),
                               "n_clusters": len(set(r.cluster.values())),
                               "accuracy": accuracy_ci(list(r.units), r.cluster, r.units, n_boot),
                               "memory": r.memory, "notes": r.notes}

    def pair(a: Run, b: Run) -> tuple[list[str], dict]:
        common = sorted(set(a.units) & set(b.units))
        d = paired_diff(common, a.cluster, a.units, b.units, n_boot)
        d["ref_only"] = len(set(a.units) - set(b.units))
        d["cand_only"] = len(set(b.units) - set(a.units))
        return common, d

    if len(refs) > 1:
        _, nd = pair(refs[0], refs[1])
        nd["half_width"] = (nd["ci95"][1] - nd["ci95"][0]) / 2 if nd["ci95"] else None
        out["noise"] = {"runs": [refs[0].name, refs[1].name], **nd}
        if nd["half_width"] is not None and delta < nd["half_width"]:
            out["notes"].append(f"delta={delta} is below the noise floor's CI half-width "
                                f"({nd['half_width']:.3f}): non-inferiority at this margin is not resolvable")

    rm = ref.memory
    for c in cands:
        common, d = pair(ref, c)
        cm = c.memory
        row = {"run": c.name, "policy": c.policy, **d, "verdict": verdict(d, delta)}
        for k in ("memory_per_call", "memory_M", "logical_M", "computed_M", "task_computed_M"):
            if rm.get(k) and cm.get(k) is not None:
                row[f"{k}_saving"] = 1 - cm[k] / rm[k]
        row["memory"] = cm
        out["comparisons"].append(row)
        for dim, gmap in ref.groups.items():
            by = defaultdict(list)
            for u in common:
                if u in gmap:
                    by[gmap[u]].append(u)
            for g, us in sorted(by.items()):
                gd = paired_diff(us, ref.cluster, ref.units, c.units, n_boot)
                out["groups"].append({"run": c.name, "dimension": dim, "group": g, **gd})
    return out


# ---------------------------------------------------------------------------------------------
# reporting
def _fmt_ci(ci) -> str:
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "-"


def _pct(x) -> str:
    return f"{100 * x:.0f}%" if isinstance(x, (int, float)) else "-"


def to_markdown(res: dict) -> str:
    L = [f"# Paired comparison: {res['dataset']} ({res['metric']})", "",
         f"Reference: `{res['reference']}` · non-inferiority margin δ = {res['delta']} · "
         f"95% CIs by cluster bootstrap (AndroTMem: base task; MMLB: document; SlideVQA: deck; XL: document set).", ""]
    L += ["## Runs", "", "| run | policy | units / clusters | accuracy [95% CI] | memory / call | history images / call (avg active) | logical | computed (agent) | computed (task, incl. aux calls) | prefill / decode time |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["runs"].items():
        a, m = r["accuracy"], r["memory"]
        L.append(f"| `{name}` | {r['policy']} | {r['n_units']} / {r['n_clusters']} | "
                 f"{a['value']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] | "
                 f"{m.get('memory_per_call', 0) / 1e3:.1f}K | {m.get('hist_img_per_call', 0) / 1e3:.1f}K | "
                 f"{m.get('logical_M', 0):.1f}M | {m.get('computed_M', 0):.1f}M | "
                 f"{m.get('task_computed_M', m.get('computed_M', 0)):.1f}M ({m.get('aux_calls', 0)} aux calls) | "
                 + (f"{m['prefill_time_s'] / 3600:.2f} h / {m['decode_time_s'] / 3600:.2f} h |"
                    if m.get("prefill_time_s") is not None and m.get("decode_time_s") is not None else "n/a |")
                 if a["value"] is not None else f"| `{name}` | {r['policy']} | 0 | - | - | - | - | - | - | - |")
    if res["noise"]:
        n = res["noise"]
        L += ["", "## Noise floor (same config twice)", "",
              f"`{n['runs'][1]}` − `{n['runs'][0]}`: **{n['diff']:+.3f}** {_fmt_ci(n['ci95'])}, "
              f"CI half-width {n['half_width']:.3f}; discordant units {n['cand_better']} / {n['ref_better']}."]
    L += ["", "## Candidates vs reference", "",
          "| run | policy | ref → cand | diff [95% CI] | verdict | discordant (cand+/ref+) | memory/call saving | computed saving (task) |",
          "|---|---|---|---|---|---|---|---|"]
    for c in res["comparisons"]:
        if c["diff"] is None:
            L.append(f"| `{c['run']}` | {c['policy']} | no common units | | | | | |")  # 8 columns
            continue
        L.append(f"| `{c['run']}` | {c['policy']} | {c['ref']:.3f} → {c['cand']:.3f} | {c['diff']:+.3f} {_fmt_ci(c['ci95'])} | "
                 f"**{c['verdict']}** | {c['cand_better']} / {c['ref_better']} | "
                 f"{_pct(c.get('memory_per_call_saving'))} | {_pct(c.get('task_computed_M_saving', c.get('computed_M_saving')))} |")
    if res["groups"]:
        L += ["", "## Breakdowns", "",
              "Positive control (AndroTMem): history-dependent `text` steps should drop clearly when history "
              "images are removed; if they do not, the diagnosis is not sensitive enough.", "",
              "| run | dimension | group | n units / clusters | ref → cand | diff [95% CI] |", "|---|---|---|---|---|---|"]
        for g in res["groups"]:
            if g["diff"] is None:
                continue
            L.append(f"| `{g['run']}` | {g['dimension']} | {g['group']} | {g['n_units']} / {g['n_clusters']} | "
                     f"{g['ref']:.3f} → {g['cand']:.3f} | {g['diff']:+.3f} {_fmt_ci(g['ci95'])} |")
    notes = res["notes"] + [f"`{k}`: {n}" for k, r in res["runs"].items() for n in r["notes"]]
    for c in res["comparisons"]:
        if c.get("ref_only") or c.get("cand_only"):
            notes.append(f"`{c['run']}`: paired on the intersection; {c['ref_only']} units only in the reference, "
                         f"{c['cand_only']} only in the candidate")
    if notes:
        L += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    return "\n".join(L) + "\n"


def pareto_plot(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(9, 6), dpi=140)
    for name, r in res["runs"].items():
        a, m = r["accuracy"], r["memory"]
        if a["value"] is None or m.get("memory_per_call") is None:
            continue
        x = m["memory_per_call"] / 1e3
        lo, hi = a["ci95"]
        is_ref = name == res["reference"] or (res["noise"] and name in res["noise"]["runs"])
        ax.errorbar(x, a["value"], yerr=[[a["value"] - lo], [hi - a["value"]]], fmt="o",
                    color="#8a8984" if is_ref else "#2a78d6", capsize=4, ms=7)
        ax.annotate(r["policy"] + ("" if not is_ref else " (ref)"), (x, a["value"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=9, color="#52514e")
    ax.set_xlabel("memory tokens per agent call (K)")
    ax.set_ylabel(f"{res['metric']} (95% cluster-bootstrap CI)")
    ax.set_title(f"{res['dataset']}: memory vs accuracy", loc="left")
    ax.grid(True, color="#e6e5e1", lw=0.8)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    f.tight_layout()
    f.savefig(path)
    plt.close(f)


def write_outputs(res: dict, out_dir: Path) -> None:
    import pandas as pd
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in res["comparisons"]:
        row = {k: v for k, v in c.items() if k not in ("memory", "ci95")}
        row["ci_lo"], row["ci_hi"] = (c["ci95"] or [None, None])
        row.update({f"cand_{k}": v for k, v in (c.get("memory") or {}).items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "compare.csv", index=False)
    g = [{**{k: v for k, v in r.items() if k != "ci95"}, "ci_lo": (r["ci95"] or [None, None])[0],
          "ci_hi": (r["ci95"] or [None, None])[1]} for r in res["groups"]]
    pd.DataFrame(g).to_csv(out_dir / "groups.csv", index=False)
    (out_dir / "compare.md").write_text(to_markdown(res))
    with open(out_dir / "compare.json", "w") as f:
        json.dump(res, f, indent=1, default=str)
    pareto_plot(res, out_dir / "pareto.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref", nargs="+", required=True, help="reference run(s); a second one gives the noise floor")
    ap.add_argument("--cand", nargs="*", default=[], help="candidate runs compared against the first reference")
    ap.add_argument("--delta", type=float, default=0.02, help="non-inferiority margin")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--out", default=None, help="directory for compare.{csv,md,json}, groups.csv, pareto.png")
    ap.add_argument("--level", choices=["step", "task"], default="step",
                    help="AndroTMem: score gold steps (AMS) or whole tasks (TCR)")
    ap.add_argument("--task-score", choices=["score", "score_official", "score_first_finish"], default="score",
                    help="AndroTMem --level task: which TCR rule (score = the run's primary protocol)")
    a = ap.parse_args(argv)
    res = compare(a.ref, a.cand, a.delta, a.boot, a.level, a.task_score)
    print(to_markdown(res))
    if a.out:
        write_outputs(res, Path(a.out))
        print(f"written to {a.out}")


if __name__ == "__main__":
    main()
