"""Error taxonomy: what kind of error is each wrong AndroTMem step?

    python -m vagent.profiling.error_taxonomy runs/<run> [runs/<run2> ...] --out analysis/<dir>

Candidate hypothesis under test: compressed memory keeps single facts but loses the relations needed
to use them - the agent acts on the RIGHT KIND of value / object, but the WRONG one. Before building
interventions we measure how often that happens in natural runs. One label per wrong step (score 0
with a prediction), rule-based and reproducible:

  action_type      predicted action type != gold type                    (progress / decision error)
  {text,tap}_partial  value / element text contains, or is contained in, the gold one (format: e.g. a
                   whole share link instead of the title)
  {text,tap}_stale    the typed value / tapped element is the gold value / element of an EARLIER step of
                   this task: history content reused in the wrong place - the memory-binding candidate
  {text,tap}_premature  ... of a LATER step: the right entity at the wrong time (step-order / progress)
  {text,tap}_other_entity  an entity of the instruction that is not on the gold path (wrong object)
  text_content     typed value matches nothing of the task                 (lost / garbled content)
  tap_near         predicted point within 2x the gold bbox                 (grounding precision)
  tap_other        any other element                                       (unclassified)
  other            remaining types (swipe direction, ...)

Entities come from the gold annotation only (instruction, gold values, gold-touched elements), never
from the model output. Each step also carries its dependency bucket (gold links: none / 1-3 / 4-10 /
>10 steps back), so binding errors can be compared between dependent and independent steps.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from vagent.profiling.compare import _androtmem_gold_links, _jsonl, _resolve, dep_distance_group

NODE = re.compile(r"<node\b[^>]*>")
ATTR = re.compile(r'(\w[\w-]*)="([^"]*)"')
BOUNDS = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")
QUOTED = re.compile(r"[\"“”'‘’「」『』《》]([^\"“”'‘’「」『』《》]{1,40})[\"“”'‘’「」『』《》]")
CJK_OR_WORD = re.compile(r"[\u4e00-\u9fff]{2,}|[A-Za-z][A-Za-z0-9_.-]{2,}")


def norm(s) -> str:
    return re.sub(r"[\s\W_]+", "", str(s or "")).lower()


def xml_nodes(xml: str) -> list[dict]:
    out = []
    for m in NODE.finditer(xml or ""):
        a = dict(ATTR.findall(m.group(0)))
        b = BOUNDS.match(a.get("bounds", ""))
        if not b:
            continue
        x0, y0, x1, y1 = map(int, b.groups())
        text = (a.get("text") or a.get("content-desc") or "").strip()
        out.append({"box": (x0, y0, x1, y1), "text": text, "area": max(1, (x1 - x0) * (y1 - y0))})
    return out


def node_at(nodes: list[dict], x, y, need_text: bool = True) -> dict | None:
    """Smallest node containing (x, y) - with text when available (labels sit on child nodes)."""
    hits = [n for n in nodes if n["box"][0] <= x <= n["box"][2] and n["box"][1] <= y <= n["box"][3]]
    if need_text and any(n["text"] for n in hits):
        hits = [n for n in hits if n["text"]]
    return min(hits, key=lambda n: n["area"]) if hits else None


def task_entities(task: dict) -> dict:
    """Normalized entities of a task from the gold annotation only, with WHERE they occur:
    {"instr": set, "typed": {entity: [gold positions]}, "touched": {entity: [gold positions]}}."""
    instr = " ".join(str(task.get(k) or "") for k in ("instruction", "instruction_en"))
    ents = {"instr": {e for e in ({norm(q) for q in QUOTED.findall(instr)} |
                                  {norm(w) for w in CJK_OR_WORD.findall(instr)}) if len(e) >= 2},
            "typed": defaultdict(list), "touched": defaultdict(list)}
    steps = [s for s in task.get("steps", []) if s.get("step_index") is not None]
    for i, st in enumerate(steps):
        af = st.get("actionForm") or {}
        for k in ("value", "app_value"):
            v = norm(af.get(k))
            if len(v) >= 2:
                ents["typed"][v].append(i)
        if af.get("action") in ("tap", "long_press") and af.get("x") is not None:
            n = node_at(xml_nodes(st.get("image_xml") or ""), af["x"], af["y"])
            t = norm((n or {}).get("text"))
            if len(t) >= 2:
                ents["touched"][t].append(i)
    return ents


def _where(v: str, ents: dict, here: int, table: str) -> str | None:
    """stale / premature / other_entity for a normalized value, or None if it is not a task entity."""
    pos = ents[table].get(v) or []
    others = [p for p in pos if p != here]
    if any(p < here for p in others):
        return "stale"
    if others:
        return "premature"
    if v in ents["instr"] or any(len(e) >= 3 and (e in v or v in e) for e in ents["instr"]):
        return "other_entity"
    return None


def classify(pred: dict, st: dict, ents: dict, here: int) -> tuple[str, dict]:
    from vagent.eval.third_party import androtmem
    na = androtmem().scorer.normalize_action_type
    af = st.get("actionForm") or {}
    g, p = na(af.get("action", "") or ""), na(pred.get("action", "") or "")
    info = {"gold_type": g, "pred_type": p}
    if g != p:
        return "action_type", info
    if g == "text":
        gv, pv = norm(af.get("value")), norm(pred.get("value"))
        info.update(gold_value=af.get("value"), pred_value=pred.get("value"))
        if pv and gv and (gv in pv or pv in gv):
            return "text_partial", info
        w = _where(pv, ents, here, "typed") or _where(pv, ents, here, "touched") if pv else None
        return (f"text_{w}" if w else "text_content"), info
    if g in ("tap", "long_press"):
        bbox = af.get("bbox") or []
        px, py = pred.get("x"), pred.get("y")
        if px is None or py is None:
            return "tap_other", info
        nodes = xml_nodes(st.get("image_xml") or "")
        pn = node_at(nodes, px, py)
        gn = node_at(nodes, af.get("x"), af.get("y")) if af.get("x") is not None else None
        info.update(pred_element=(pn or {}).get("text"), gold_element=(gn or {}).get("text"))
        pt, gt = norm((pn or {}).get("text")), norm((gn or {}).get("text"))
        if len(bbox) == 4:
            x0, y0, x1, y1 = bbox
            w, h = x1 - x0, y1 - y0
            if x0 - w / 2 <= px <= x1 + w / 2 and y0 - h / 2 <= py <= y1 + h / 2:
                return "tap_near", info
        if pt and gt and pt != gt and (gt in pt or pt in gt):
            return "tap_partial", info
        if pt and pt != gt:
            w = _where(pt, ents, here, "touched") or _where(pt, ents, here, "typed")
            if w:
                return f"tap_{w}", info
        return "tap_other", info
    return "other", info


def analyze_run(run_dir: str | Path, max_examples: int = 40) -> dict:
    run_dir = Path(run_dir)
    man = json.load(open(run_dir / "manifest.json"))
    gt_file = _resolve((man.get("dataset") or {}).get("gt_file"))
    eps = [json.load(open(p)) for p in sorted((run_dir / "episodes").glob("*.json"))]
    tids = {str(e.get("extra", {}).get("task_id") or e["sample_id"]) for e in eps}
    preds: dict[tuple[str, str], dict] = {}
    for r in _jsonl(run_dir / "predictions_androtmem.jsonl"):
        preds[(str(r["task_id"]), str(r["step_index"]))] = (r.get("prediction") or {}).get("action") or {}
    glinks = _androtmem_gold_links(run_dir, gt_file, tids)
    tasks = {}
    for t in _jsonl(gt_file):
        if str(t.get("task_id")) in tids:
            tasks[str(t["task_id"])] = t
            if len(tasks) == len(tids):
                break
    counts: dict[str, Counter] = defaultdict(Counter)
    n_steps: Counter = Counter()
    examples: list[dict] = []
    for e in eps:
        tid = str(e.get("extra", {}).get("task_id") or e["sample_id"])
        task = tasks.get(tid)
        if task is None:
            continue
        ents = task_entities(task)
        gsteps = [s for s in task.get("steps", []) if s.get("step_index") is not None]
        scores = e.get("step_scores") or {}
        for i, st in enumerate(gsteps):
            sid = str(st["step_index"])
            dep = dep_distance_group(i, (glinks.get(tid) or {}).get(sid) or [])
            n_steps[dep] += 1
            if float(scores.get(sid, 0) or 0) > 0 or (tid, sid) not in preds:
                continue
            label, info = classify(preds[(tid, sid)], st, ents, i)
            counts[dep][label] += 1
            if label.endswith(("_stale", "_other_entity")) and len(examples) < max_examples:
                examples.append({"task": tid, "step": i, "dep": dep, "label": label, **info})
    total = Counter()
    for c in counts.values():
        total.update(c)
    return {"run": run_dir.name, "n_steps_by_dep": dict(n_steps), "wrong_by_dep": {k: dict(v) for k, v in counts.items()},
            "wrong_total": dict(total), "examples": examples}


LABELS = ("action_type", "text_partial", "text_stale", "text_premature", "text_other_entity", "text_content",
          "tap_near", "tap_partial", "tap_stale", "tap_premature", "tap_other_entity", "tap_other", "other")
BINDING = ("text_stale", "text_other_entity", "tap_stale", "tap_other_entity")  # memory-binding candidates


def to_markdown(results: list[dict]) -> str:
    L = ["# Exp C pilot: error types of wrong AndroTMem steps", "",
         "Rule-based, one label per wrong step (see `vagent/profiling/error_taxonomy.py`). Memory-binding "
         "candidates = *_stale (an EARLIER step's entity reused in the wrong place) + *_other_entity (an instruction "
         "entity off the gold path). *_premature (a LATER step's entity) is a step-order error.", ""]
    for r in results:
        tot = sum(r["wrong_total"].values()) or 1
        L += [f"## `{r['run']}`", "", "| label | wrong steps | share |", "|---|---|---|"]
        for lab in LABELS:
            n = r["wrong_total"].get(lab, 0)
            L.append(f"| {lab} | {n} | {n / tot:.1%} |")
        L += ["", "Memory-binding candidates among wrong steps, by dependency distance (gold links):", "",
              "| dependency | steps | wrong | binding candidates | share of wrong |", "|---|---|---|---|---|"]
        for dep in ("none", "1-3", "4-10", ">10"):
            c = r["wrong_by_dep"].get(dep, {})
            w = sum(c.values())
            b = sum(c.get(k, 0) for k in BINDING)
            L.append(f"| {dep} | {r['n_steps_by_dep'].get(dep, 0)} | {w} | {b} | {b / max(w, 1):.1%} |")
        if r["examples"]:
            L += ["", "Memory-binding candidates (for manual review):", "", "| step | dep | label | gold | predicted |", "|---|---|---|---|---|"]
            for x in r["examples"][:20]:
                g = x.get("gold_value") or x.get("gold_element") or ""
                p = x.get("pred_value") or x.get("pred_element") or ""
                L.append(f"| {x['step']} | {x['dep']} | {x['label']} | {str(g)[:40]} | {str(p)[:40]} |")
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = [analyze_run(d) for d in a.run_dirs]
    md = to_markdown(res)
    print(md)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "error_taxonomy.md").write_text(md)
        json.dump(res, open(out / "error_taxonomy.json", "w"), indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()


def export_sample(run_dir: str | Path, out_csv: str | Path, n: int = 60, seed: int = 0) -> int:
    """Random sample of wrong steps (all labels) for MANUAL labeling: the rule labels are a first pass and
    under-count wrong-object errors (elements without text, same-label instances, near-duplicate items)."""
    import csv
    import random
    run_dir = Path(run_dir)
    man = json.load(open(run_dir / "manifest.json"))
    ds = man.get("dataset") or {}
    gt_file, img_root = _resolve(ds.get("gt_file")), _resolve(ds.get("image_root"))
    eps = [json.load(open(p)) for p in sorted((run_dir / "episodes").glob("*.json"))]
    tids = {str(e.get("extra", {}).get("task_id") or e["sample_id"]) for e in eps}
    preds = {(str(r["task_id"]), str(r["step_index"])): (r.get("prediction") or {}).get("action") or {}
             for r in _jsonl(run_dir / "predictions_androtmem.jsonl")}
    glinks = _androtmem_gold_links(run_dir, gt_file, tids)
    rows = []
    for t in _jsonl(gt_file):
        tid = str(t.get("task_id"))
        if tid not in tids:
            continue
        e = next(x for x in eps if str(x.get("extra", {}).get("task_id") or x["sample_id"]) == tid)
        ents, ss = task_entities(t), e.get("step_scores") or {}
        steps = [s for s in t.get("steps", []) if s.get("step_index") is not None]
        for i, st in enumerate(steps):
            sid = str(st["step_index"])
            if float(ss.get(sid, 0) or 0) > 0 or (tid, sid) not in preds:
                continue
            pred = preds[(tid, sid)]
            lab, info = classify(pred, st, ents, i)
            prev = [steps[j].get("extra_info", {}).get("summary_en", "") for j in range(max(0, i - 3), i)]
            rows.append({"task_id": tid, "step": i, "n_steps": len(steps), "rule_label": lab,
                         "dependency": dep_distance_group(i, (glinks.get(tid) or {}).get(sid) or []),
                         "instruction": t.get("instruction_en") or t.get("instruction"),
                         "previous_3_gold_steps": " | ".join(prev),
                         "gold_step": (st.get("extra_info") or {}).get("summary_en", ""),
                         "gold_action": json.dumps(st.get("actionForm"), ensure_ascii=False),
                         "pred_action": json.dumps(pred, ensure_ascii=False),
                         "pred_element": info.get("pred_element"), "gold_element": info.get("gold_element"),
                         "screenshot": str(Path(img_root) / st.get("image_name", "")),
                         "manual_label": "", "notes": ""})
    random.Random(seed).shuffle(rows)
    rows = rows[:n]
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return len(rows)
