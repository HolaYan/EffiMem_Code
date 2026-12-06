"""Stratified case analysis (tab:case:strata): serial (serial-gate by default) vs joint learned controller, Qwen3-VL-8B, dev 200.

Decision windows
  AndroTMem : a gold step with >=1 annotated link (AndroTMem extra_info.links) whose action both arms produced.
              Replay keeps the screens identical across arms, so labels are arm-independent.
  Documents : the final answer call of a task answered by both arms (MMLB + LongDocURL + XL-DocBench pooled).
N      = windows in the stratum.
N_dep  = windows with a verified information dependency on history:
         AndroTMem: a link with relation context_use / entity_binding; documents: >=1 gold evidence page
         observed before the final call in both arms.
E_S/E_J= fraction of N_dep windows whose required source (linked source screen / evidence page) is held in a
         compressed representation (verbatim text, thumbnail or placeholder) in the consumer call's prompt.
dQ     = joint - serial on the window's correctness (step score / task score), percentage points, paired
         bootstrap CI clustered by task (10,000 resamples, seed 0).
dT     = joint - serial measured window latency in ms (AndroTMem: consumer call latency + controller time of
         that call; documents: whole-task wall time).
dU     = joint - serial uncached prompt tokens (AndroTMem: the consumer call; documents: sum over the task).
"""
import json, glob, os, re, sys, html, collections
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
BUDGET = 8000
rng = np.random.default_rng(0)

def last_run(pat):
    rs = [r for r in sorted(glob.glob(pat)) if os.path.exists(r + "/summary.json")]
    assert rs, pat
    return rs[-1]

SERIAL = os.environ.get("SERIAL", "sgate")  # primary serial allocator (serial-gate); "sledger" for the ledger control
OUT = f"runs/case_strata/{SERIAL}"
os.makedirs(OUT, exist_ok=True)
RUNS = {d: {"S": last_run(f"runs/v11_{d}_L_{SERIAL}_v11_main_*"), "J": last_run(f"runs/v11_{d}_L_joint_v11_main_*")}
        for d in ("atm", "mmlb", "longdocurl", "xldocbench")}

# ----------------------------------------------------------------------------- memory-log reconstruction
def base_id(sid):
    return sid.split("@")[0]

def load_records(run, episode_id):
    p = f"{run}/memory/{episode_id}.jsonl"
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p)]

def replay_memory(recs):
    """Yield (record, rep, items, ctrl_s_of_call) in order. rep maps a base image id to its representation when the
    call's prompt is built (ops of the record are applied first): native | text | thumb | placeholder.
    A `compress` op adds a verbatim-text twin (<id>@xml) beside the native image; the native image leaves the prompt
    only through an `evict` op naming it, after which the twin (text) or a compact thumbnail stands in, or nothing
    (placeholder) when the twin was evicted too."""
    native, twin, thumb, items, prev_alloc = {}, {}, {}, {}, 0.0
    for rec in recs:
        st = rec["state"]
        added = list(st.get("items") or []) + list((st.get("delta") or {}).get("added", []))
        for it in added:
            items[it["id"]] = it
            if it.get("is_image"):
                th = (it.get("meta") or {}).get("thumb_of")
                if th:
                    thumb[base_id(th)] = True
                else:
                    native[it["id"]] = True
        for op in rec.get("ops", []):
            if op["op"] == "compress":
                for sid in op["seg_ids"]:
                    twin[base_id(sid)] = "text"
            elif op["op"] == "evict":
                for sid in op["seg_ids"]:
                    if "@" in sid:
                        twin[base_id(sid)] = "placeholder"
                    else:
                        native[sid] = False
        rep = {}
        for bid, alive in native.items():
            if alive:
                rep[bid] = "native"
            elif thumb.get(bid):
                rep[bid] = "thumb"
            else:
                rep[bid] = twin.get(bid, "placeholder")
        store = st.get("store") or {}
        alloc = float(store.get("alloc_s") or 0.0)  # cumulative controller seconds (search_s is a subset of it)
        ctrl = alloc - prev_alloc if alloc >= prev_alloc else alloc
        prev_alloc = alloc
        yield rec, rep, items, ctrl

def uncached(rec):
    pr = rec.get("prompt") or {}
    return float(pr.get("prompt_tokens", 0) or 0) - float(pr.get("cached_tokens", 0) or 0)

def call_latency(run):
    df = pd.read_parquet(run + "/calls.parquet", columns=["call_id", "latency_s", "usage_id"])
    return dict(zip(df.call_id, df.latency_s))

def episodes(run):
    out = {}
    for f in glob.glob(run + "/episodes/*.json"):
        e = json.load(open(f)); out[str(e["sample_id"])] = e
    return out

# ----------------------------------------------------------------------------- bootstrap
def paired(vals, clusters, scale=1.0, n=10000):
    vals = np.asarray(vals, float) * scale
    if len(vals) == 0:
        return (float("nan"),) * 3
    cl = np.asarray(clusters); uniq = np.unique(cl)
    idx = {c: np.flatnonzero(cl == c) for c in uniq}
    sums = np.array([vals[idx[c]].sum() for c in uniq]); cnts = np.array([len(idx[c]) for c in uniq])
    bs = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        bs.append(sums[pick].sum() / cnts[pick].sum())
    return vals.mean(), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

# ----------------------------------------------------------------------------- AndroTMem
NODE_RE = re.compile(r"<node ([^>]*?)/?>")
ATTR_RE = re.compile(r'([\w-]+)="([^"]*)"')
BOUNDS_RE = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")
SPATIAL_RE = re.compile(r"\u7b2c[\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\d]+[\u4e2a\u6761\u9879\u4f4d\u884c\u5217]|\u9996\u4e2a|\u6700[\u4e0a\u4e0b\u5de6\u53f3\u524d\u540e]|\u4e0a\u65b9|\u4e0b\u65b9|\u4e0a\u9762|\u4e0b\u9762|\u5de6\u4fa7|\u53f3\u4fa7|\u5de6\u8fb9|\u53f3\u8fb9|\u9876\u90e8|\u5e95\u90e8|\u6392\u5728|\u4f4d\u7f6e|\u5217\u8868\u4e2d|\u65c1\u8fb9|\u9644\u8fd1|\u4e2d\u95f4|\u6700\u540e\u4e00\u4e2a|\u5012\u6570|\u987a\u5e8f|\u6392\u5e8f|\u6ed1\u52a8|\u6eda\u52a8|\u7ffb\u9875")
STATE_RE = re.compile(r"\u5f00\u5173|\u52fe\u9009|\u9009\u4e2d|\u5df2\u9009|\u672a\u9009|\u56fe\u6807|\u6309\u94ae\u72b6\u6001|\u5207\u6362|\u6253\u5f00\u72b6\u6001|\u5173\u95ed\u72b6\u6001|\u542f\u7528|\u7981\u7528|\u72b6\u6001\u4e3a|\u5df2\u5f00\u542f|\u5df2\u5173\u95ed|\u52fe\u4e0a|\u53d6\u6d88\u52fe\u9009|\u590d\u9009|\u5355\u9009|\u6807\u8bb0\u4e3a")
ICON_CLASSES = ("ImageView", "ImageButton", "CheckBox", "Switch", "RadioButton", "ToggleButton", "CheckedTextView")
INFO_REL = {"context_use", "entity_binding"}

def parse_nodes(xml):
    nodes = []
    for m in NODE_RE.finditer(xml or ""):
        a = dict(ATTR_RE.findall(m.group(1)))
        b = BOUNDS_RE.match(a.get("bounds", ""))
        if not b:
            continue
        x1, y1, x2, y2 = map(int, b.groups())
        a["_b"] = (x1, y1, x2, y2); a["_area"] = max(1, (x2 - x1) * (y2 - y1))
        a["text"] = html.unescape(a.get("text", "")); a["content-desc"] = html.unescape(a.get("content-desc", ""))
        nodes.append(a)
    return nodes

def screen_strings(nodes):
    out = set()
    for a in nodes:
        for k in ("text", "content-desc"):
            v = a.get(k, "").strip()
            if len(v) >= 2:
                out.add(v)
    return out

def target_node(nodes, af):
    """Deepest (smallest) node with a label under the action's bbox centre / tap point."""
    bbox = af.get("bbox") or []
    try:
        if len(bbox) == 4:
            x = (float(bbox[0]) + float(bbox[2])) / 2; y = (float(bbox[1]) + float(bbox[3])) / 2
        else:
            x, y = float(af.get("x")), float(af.get("y"))
    except (TypeError, ValueError):
        return None
    cands = [a for a in nodes if a["_b"][0] <= x <= a["_b"][2] and a["_b"][1] <= y <= a["_b"][3]]
    labelled = [a for a in cands if a["text"].strip() or a["content-desc"].strip()]
    pool = labelled or cands
    return min(pool, key=lambda a: a["_area"]) if pool else None

def entity_string(step, nodes):
    af = step["actionForm"]; act = af.get("action")
    if act == "text":
        v = (af.get("value") or "").strip(); return v if len(v) >= 2 else ""
    if act in ("tap", "long_press", "double_tap"):
        n = target_node(nodes, af)
        if n is None:
            return ""
        v = n["text"].strip() or n["content-desc"].strip()
        return v if len(v) >= 2 else ""
    return ""

def icon_like(step, nodes):
    af = step["actionForm"]
    if af.get("action") not in ("tap", "long_press", "double_tap"):
        return False
    n = target_node(nodes, af)
    if n is None:
        return False
    cls = n.get("class", "")
    return (not n["text"].strip()) and (any(c in cls for c in ICON_CLASSES) or bool(n["content-desc"].strip())) \
        or n.get("checkable") == "true" or n.get("checked") == "true" or n.get("selected") == "true"

def atm_windows():
    S, J = RUNS["atm"]["S"], RUNS["atm"]["J"]
    epS, epJ = episodes(S), episodes(J)
    dev = set(epS) & set(epJ)
    latS, latJ = call_latency(S), call_latency(J)
    rows = []
    n_tasks = 0
    for line in open("data/AndroTMem-Bench/merged_anno_new.jsonl"):
        head = line[:200]
        tid = re.search(r'"task_id":\s*"([^"]+)"', head)
        if not tid or tid.group(1) not in dev:
            continue
        t = json.loads(line); tid = t["task_id"]; n_tasks += 1
        steps = t["steps"]; pos = {st["step_index"]: i for i, st in enumerate(steps)}
        nodes = [parse_nodes(st.get("image_xml")) for st in steps]
        strings = [screen_strings(nd) for nd in nodes]
        tok = [942.0] * len(steps)  # native screenshot tokens per gold screen; replaced by the logged item tokens below
        eid = f"androtmem__{tid}"
        # per-arm: representation at each call, uncached tokens, latency
        arm = {}
        for name, run, lat in (("S", S, latS), ("J", J, latJ)):
            per_step = {}
            gold_item = {}
            for rec, rep, items, ctrl in replay_memory(load_records(run, eid)):
                for iid, it in items.items():
                    gs = (it.get("meta") or {}).get("gold_step")
                    if gs is not None and it.get("is_image") and not (it.get("meta") or {}).get("thumb_of"):
                        gold_item.setdefault(str(gs), iid)
                        if gs in pos and it.get("tokens"):
                            tok[pos[gs]] = float(it["tokens"])
                per_step[rec["step"]] = {"rep": rep, "U": uncached(rec),
                                         "T": 1000.0 * (float(lat.get(rec["call_id"], float("nan"))) + ctrl)}
            arm[name] = (per_step, gold_item)
        scS, scJ = epS[tid]["step_scores"], epJ[tid]["step_scores"]
        for c, st in enumerate(steps):
            links = (st.get("extra_info") or {}).get("links") or []
            if c == 0 or not links:
                continue
            sid = st["step_index"]
            if sid not in scS or sid not in scJ or c not in arm["S"][0] or c not in arm["J"][0]:
                continue
            srcs_all = sorted({pos[l["source"]] for l in links if l.get("source") in pos and pos[l["source"]] < c})
            srcs_info = sorted({pos[l["source"]] for l in links if l.get("relation") in INFO_REL
                                and l.get("source") in pos and pos[l["source"]] < c})
            if not srcs_all:
                continue
            srcs = srcs_info or srcs_all
            ent = entity_string(st, nodes[c])
            ev_text = " ".join((l.get("evidence") or "") for l in links) + " " + \
                " ".join(s.get("content", "") + s.get("description", "") for s in ((st.get("extra_info") or {}).get("status") or []))
            text_suff = bool(ent) and any(any(ent in s for s in strings[q]) for q in srcs)
            spatial = bool(SPATIAL_RE.search(ev_text)) or st["actionForm"].get("action") in ("swipe", "swipe_two_points", "scroll")
            icon = icon_like(st, nodes[c]) or bool(STATE_RE.search(ev_text))
            cross = any(c - q >= 2 for q in srcs)
            # pre-decision cost profile: native tokens observed after the oldest required source exceed the budget
            pressure = any(sum(tok[q + 1:c + 1]) > BUDGET for q in srcs)
            distract = bool(ent) and sum(1 for k in range(c) if k not in srcs and any(ent in s for s in strings[k])) >= 1
            row = {"domain": "atm", "task": tid, "window": sid, "pos": c, "n_steps": len(steps), "dep": bool(srcs_info),
                   "srcs": srcs, "entity": ent, "text_sufficient": text_suff, "spatial": spatial, "icon_state": icon,
                   "cross": cross, "pressure": pressure, "distractor": distract,
                   "qS": float(scS[sid]), "qJ": float(scJ[sid])}
            for name in ("S", "J"):
                per_step, gold_item = arm[name]
                rep = per_step[c]["rep"]
                comp = None
                if srcs_info:
                    reps = [rep.get(gold_item.get(steps[q]["step_index"], ""), "missing") for q in srcs_info]
                    comp = any(r != "native" for r in reps)
                    row[f"reps{name}"] = reps
                row[f"E{name}"] = comp; row[f"U{name}"] = per_step[c]["U"]; row[f"T{name}"] = per_step[c]["T"]
            rows.append(row)
    print(f"[atm] tasks {n_tasks}, windows {len(rows)}, dep windows {sum(r['dep'] for r in rows)}", file=sys.stderr)
    return rows

# ----------------------------------------------------------------------------- documents
def doc_meta():
    """sample_id -> (evidence_pages:set[int], sources:set[str], unanswerable:bool) per dataset."""
    meta = {"mmlb": {}, "longdocurl": {}, "xldocbench": {}}
    S = json.load(open("data/MMLongBench-Doc/data/samples.json"))
    for i, s in enumerate(S):
        ev = eval(s["evidence_pages"]) if isinstance(s["evidence_pages"], str) else s["evidence_pages"]
        src = eval(s["evidence_sources"]) if isinstance(s["evidence_sources"], str) else s["evidence_sources"]
        meta["mmlb"][f"{i:04d}"] = (set(int(p) for p in ev), set(src), str(s.get("answer_format")) == "None")
    for line in open("data/LongDocURL/LongDocURL_public_with_subtask_category.jsonl"):
        r = json.loads(line)
        src = r.get("evidence_sources") or []
        if isinstance(src, str):
            src = eval(src)
        meta["longdocurl"][str(r["question_id"])] = (set(int(p) for p in (r.get("evidence_pages") or [])), set(src),
                                                      str(r.get("answer_format")) == "None")
    for line in open("data/XL-DocBench/data/qa_single_doc.jsonl"):
        q = json.loads(line); md = q.get("metadata") or {}
        pages = set()
        for e in (q.get("document") or {}).get("evidence_items") or []:
            pages.update(int(p) for p in (e.get("pages") or []))
        meta["xldocbench"][str(q["question_id"])] = (pages, set(md.get("evidence_sources") or []), bool(md.get("is_unanswerable")))
    return meta

TEXT_SRC = {"Pure-text (Plain-text)", "Text"}
TABLE_SRC = {"Table", "Chart", "Layout", "Generalized-text (Layout)"}
FIG_SRC = {"Figure", "Image", "Image (Figure)"}

def doc_arm(run, eid, evidence):
    recs = load_records(run, eid)
    if not recs:
        return None
    seen_pages, nonev_pages, U, first_ev_step, tok_after = set(), set(), 0.0, None, 0.0
    page_items = collections.defaultdict(list)
    rep_final = {}
    for rec, rep, items, ctrl in replay_memory(recs):
        U += uncached(rec); rep_final = rep
        for it in (rec["state"].get("items") or []) + (rec["state"].get("delta") or {}).get("added", []):
            if not it.get("is_image"):
                continue
            m = it.get("meta") or {}
            if m.get("thumb_of") or m.get("crop"):
                continue
            pg = m.get("page")
            if pg is None:
                continue
            pg = int(pg)
            if first_ev_step is not None:
                tok_after += float(it.get("tokens") or 0)
            if pg in evidence:
                page_items[pg].append(it["id"]); seen_pages.add(pg)
                if first_ev_step is None:
                    first_ev_step = rec["step"]
            else:
                nonev_pages.add(pg)
    comp = None
    if seen_pages:
        comp = any(all(rep_final.get(i) != "native" for i in page_items[p]) for p in seen_pages)
    return {"seen": seen_pages, "nonev": nonev_pages, "U": U, "E": comp, "pressure": tok_after > BUDGET,
            "reps": {p: [rep_final.get(i) for i in page_items[p]] for p in seen_pages}}

def doc_windows():
    meta = doc_meta(); rows = []
    for d in ("mmlb", "longdocurl", "xldocbench"):
        S, J = RUNS[d]["S"], RUNS[d]["J"]; epS, epJ = episodes(S), episodes(J)
        known = TEXT_SRC | TABLE_SRC | FIG_SRC
        unk = collections.Counter(x for sid in set(epS) & set(epJ) for x in meta[d][sid][1] if x not in known)
        if unk:
            print(f"[{d}] evidence sources outside the label sets: {dict(unk)}", file=sys.stderr)
        for sid in sorted(set(epS) & set(epJ)):
            ev, src, unans = meta[d][sid]
            eS, eJ = epS[sid], epJ[sid]
            aS, aJ = doc_arm(S, eS["episode_id"], ev), doc_arm(J, eJ["episode_id"], ev)
            if aS is None or aJ is None:
                continue
            dep = bool(ev) and bool(aS["seen"]) and bool(aJ["seen"])
            row = {"domain": "doc", "dataset": d, "task": sid, "window": "final", "dep": dep,
                   "evidence_pages": sorted(ev), "sources": sorted(src),
                   "text_sufficient": bool(src) and src <= TEXT_SRC,
                   "spatial": bool(src & TABLE_SRC), "icon_state": bool(src & FIG_SRC),
                   "cross": len(ev) >= 2,
                   "pressure": dep and aS["pressure"] and aJ["pressure"],
                   "distractor": unans or (len(aS["nonev"]) >= 2 and len(aJ["nonev"]) >= 2),
                   "qS": float(eS["score"]), "qJ": float(eJ["score"]),
                   "ES": aS["E"] if dep else None, "EJ": aJ["E"] if dep else None,
                   "US": aS["U"], "UJ": aJ["U"], "TS": 1000.0 * eS["wall_s"], "TJ": 1000.0 * eJ["wall_s"],
                   "repsS": {str(k): v for k, v in aS["reps"].items()}, "repsJ": {str(k): v for k, v in aJ["reps"].items()}}
            rows.append(row)
        print(f"[{d}] windows {sum(r['dataset']==d for r in rows)}, dep {sum(r['dep'] for r in rows if r['dataset']==d)}", file=sys.stderr)
    return rows

# ----------------------------------------------------------------------------- table
STRATA = [("text_sufficient", "Text-sufficient evidence"), ("spatial", "Table or spatial relation"),
          ("icon_state", "Icon or selected control state"), ("cross", "Cross-screen dependency"),
          ("pressure", "Early-rewrite cost pressure"), ("distractor", "Distractor or conflicting evidence")]
DOC_NAMES = {"icon_state": "Figure or image evidence", "cross": "Cross-page dependency"}

def summarize(rows, domain):
    out = []
    for key, name in STRATA:
        sub = [r for r in rows if r[key]]
        dep = [r for r in sub if r["dep"]]
        N, Nd = len(sub), len(dep)
        ES = np.mean([r["ES"] for r in dep if r["ES"] is not None]) * 100 if dep else float("nan")
        EJ = np.mean([r["EJ"] for r in dep if r["EJ"] is not None]) * 100 if dep else float("nan")
        def flat(v):
            if isinstance(v, dict):
                return [x for vv in v.values() for x in flat(vv)]
            if isinstance(v, list):
                return [x for x in v if isinstance(x, str)]
            return []
        repc = {a: collections.Counter(x for r in dep for x in flat(r.get(f"reps{a}"))) for a in ("S", "J")}
        cl = [r["task"] for r in sub]
        dQ = paired([r["qJ"] - r["qS"] for r in sub], cl, 100.0)
        dT = paired([r["TJ"] - r["TS"] for r in sub if np.isfinite(r["TJ"]) and np.isfinite(r["TS"])],
                    [r["task"] for r in sub if np.isfinite(r["TJ"]) and np.isfinite(r["TS"])])
        dU = paired([r["UJ"] - r["US"] for r in sub], cl)
        out.append({"stratum": name if domain == "atm" else DOC_NAMES.get(key, name), "key": key, "N": N, "N_dep": Nd,
                    "E_S": ES, "E_J": EJ, "dQ": dQ, "dT": dT, "dU": dU, "reps": {a: dict(c) for a, c in repc.items()},
                    "qS": np.mean([r["qS"] for r in sub]) if sub else float("nan"),
                    "qJ": np.mean([r["qJ"] for r in sub]) if sub else float("nan")})
    # all windows reference line
    cl = [r["task"] for r in rows]
    out.append({"stratum": "All windows", "key": "all", "N": len(rows), "N_dep": sum(r["dep"] for r in rows),
                "E_S": np.mean([r["ES"] for r in rows if r["ES"] is not None]) * 100,
                "E_J": np.mean([r["EJ"] for r in rows if r["EJ"] is not None]) * 100,
                "dQ": paired([r["qJ"] - r["qS"] for r in rows], cl, 100.0),
                "dT": paired([r["TJ"] - r["TS"] for r in rows if np.isfinite(r["TJ"]) and np.isfinite(r["TS"])],
                             [r["task"] for r in rows if np.isfinite(r["TJ"]) and np.isfinite(r["TS"])]),
                "dU": paired([r["UJ"] - r["US"] for r in rows], cl),
                "qS": np.mean([r["qS"] for r in rows]), "qJ": np.mean([r["qJ"] for r in rows])})
    return out

def fmt_ci(m, lo, hi, nd=1):
    return f"${m:+.{nd}f}$ [${lo:+.{nd}f}$, ${hi:+.{nd}f}$]"

def tex_rows(summ):
    lines = []
    for s in summ:
        dQ = fmt_ci(*s["dQ"]); dT = f"${s['dT'][0]:+,.0f}$".replace(",", "{,}"); dU = f"${s['dU'][0]:+,.0f}$".replace(",", "{,}")
        lines.append(f"    {s['stratum']} & {s['N']} / {s['N_dep']} & {s['E_S']:.0f} / {s['E_J']:.0f} & {dQ} & {dT} & {dU} \\\\")
    return "\n".join(lines)

if __name__ == "__main__":
    atm = atm_windows(); doc = doc_windows()
    with open(f"{OUT}/windows_atm.jsonl", "w") as f:
        for r in atm: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{OUT}/windows_doc.jsonl", "w") as f:
        for r in doc: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res = {"atm": summarize(atm, "atm"), "doc": summarize(doc, "doc"),
           "per_dataset": {d: summarize([r for r in doc if r["dataset"] == d], "doc") for d in ("mmlb", "longdocurl", "xldocbench")},
           "runs": RUNS}
    json.dump(res, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
    for dom in ("atm", "doc"):
        print(f"==== {dom}")
        for s in res[dom]:
            print(f"{s['stratum']:36s} N={s['N']:5d} Ndep={s['N_dep']:5d} E_S={s['E_S']:5.1f} E_J={s['E_J']:5.1f} "
                  f"qS={s['qS']:.3f} qJ={s['qJ']:.3f} dQ={s['dQ'][0]:+.1f} [{s['dQ'][1]:+.1f},{s['dQ'][2]:+.1f}] "
                  f"dT={s['dT'][0]:+.0f} [{s['dT'][1]:+.0f},{s['dT'][2]:+.0f}] dU={s['dU'][0]:+.0f} [{s['dU'][1]:+.0f},{s['dU'][2]:+.0f}] reps={s.get('reps')}")
        print(tex_rows(res[dom]))
    for d, summ in res["per_dataset"].items():
        print(f"---- {d}")
        for s in summ:
            print(f"{s['stratum']:36s} N={s['N']:4d} Ndep={s['N_dep']:4d} E_S={s['E_S']:5.1f} E_J={s['E_J']:5.1f} dQ={s['dQ'][0]:+.1f} dT={s['dT'][0]:+.0f} dU={s['dU'][0]:+.0f}")
