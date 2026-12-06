"""OCR validation (docs/gui-ocr-workflow.md) step 1: how much of the screen text does OCR recover?
No agent runs, no GPU: compares an OCR cache (ocr_precompute.py) with the AndroTMem UI-hierarchy XML as a weak
reference, on the probe sample.

    python experiments/ocr_quality.py --ocr data/ocr_cache/ppocrv5_server [data/ocr_cache/ppocrv5_mobile] \
        --limit 200 --shuffle --seed 0 --out runs/ocr_quality

Per screenshot with XML: the XML's visible text items, split into `text` (rendered text: OCR should see it) and
`desc` (content-desc only: accessibility labels of icons, usually NOT drawn - OCR is not expected to find them).
An item counts as found if its normalized string (lower case, no spaces / punctuation) is a substring of the
normalized OCR text of the screen, or matches one OCR line with similarity >= 0.8.
  item recall (text / desc)   share of XML items found;  char recall: share of XML text characters in matching runs
  line precision (proxy)      share of OCR lines that match some XML item (low values can be correct: WebView /
                              image text the XML does not carry)
  extra coverage              screens WITHOUT XML text where OCR finds text (13% of screens have no XML at all)
  length                      characters of the distilled text block, OCR vs XML (same 1000-char cap), truncation
  time                        OCR seconds per screenshot (from the cache)
Split by XML coverage (share of the screen the XML text can stand in for) and for the screens later steps depend
on (gold links context_use / entity_binding: the screens whose text matters most). A min_score sweep shows the
recall / precision trade-off of the recognition-confidence cut (substring matching only, for speed).
Also writes 30 random screens side by side (examples.md) for a look by eye.
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, ".")

from vagent.config import load_yaml  # noqa: E402
from vagent.datasets import get_adapter  # noqa: E402
from vagent.memory.history_images import resolve_link_source  # noqa: E402
from vagent.memory.ocr_text import OcrStore, ocr_distill, reading_order  # noqa: E402
from vagent.memory.xml_text import _visible, coverage_detail, distill, parse_nodes, read_xml, screen_size  # noqa: E402

SWEEP = (0.0, 0.3, 0.5, 0.7, 0.9)
COV_BUCKETS = ((0.0, 0.2, "cov<0.2"), (0.2, 0.6, "cov 0.2-0.6"), (0.6, 1.01, "cov>=0.6"))
RELATIONS = ("context_use", "entity_binding")


def norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", str(s or "").lower())


def xml_items(xml: str | None) -> tuple[list[str], list[str]]:
    """Visible (text items, content-desc-only items), deduplicated, normalized strings kept non-empty."""
    nodes = parse_nodes(xml)
    W, H = screen_size(nodes)
    text, desc, seen = [], [], set()
    for n in nodes:
        if not _visible(n, W, H):
            continue
        for kind, s in (("text", n.text), ("desc", n.desc if not n.text else "")):
            k = norm(s)
            if k and k not in seen:
                seen.add(k)
                (text if kind == "text" else desc).append(k)
    return text, desc


def found(item: str, concat: str, lines: list[str], thr: float = 0.8) -> bool:
    if item in concat:
        return True
    for ln in lines:
        sm = difflib.SequenceMatcher(None, item, ln, autojunk=False)
        if sm.real_quick_ratio() >= thr and sm.quick_ratio() >= thr and sm.ratio() >= thr:
            return True
    return False


def char_hits(item: str, concat: str) -> int:
    sm = difflib.SequenceMatcher(None, item, concat, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks() if b.size >= 2)


def dependency_sources(task: dict, steps: list[dict]) -> set[int]:
    index_of = {str(s.get("step_index")): i for i, s in enumerate(steps)}
    out = set()
    for pos, st in enumerate(steps):
        for ln in ((st.get("extra_info") or {}).get("links") or []):
            if isinstance(ln, dict) and ln.get("relation") in RELATIONS:
                src = resolve_link_source(ln, index_of)
                if src is not None and src < pos:
                    out.add(src)
    return out


def screen_rows(samples, store: OcrStore, xml_root, min_score: float) -> list[dict]:
    rows = []
    for s in samples:
        steps = [x for x in s.data.get("steps", []) if x.get("step_index") is not None]
        deps = dependency_sources(s.data, steps)
        for pos, st in enumerate(steps):
            lines = store.lines(s.id, pos)
            if lines is None:
                continue
            xml = read_xml(st.get("image_xml"), xml_root)
            t_items, d_items = xml_items(xml)
            kept = [l for l in reading_order(lines) if l.score >= min_score]
            ocr_norm = [norm(l.text) for l in kept if norm(l.text)]
            concat = "".join(ocr_norm)
            xml_concat = "".join(t_items + d_items)
            sweep = {}
            for t in SWEEP:
                cc = "".join(norm(l.text) for l in lines if l.score >= t)
                sweep[t] = {"text_found": sum(i in cc for i in t_items),
                            "lines": sum(1 for l in lines if l.score >= t and norm(l.text)),
                            "lines_match": sum(1 for l in lines if l.score >= t and norm(l.text)
                                               and norm(l.text) in xml_concat)}
            od = ocr_distill(lines, min_score=min_score)
            xd = distill(xml) if xml else None
            rows.append({
                "task_id": s.id, "gold_pos": pos, "image_name": st.get("image_name"), "has_xml": bool(xml),
                "coverage": coverage_detail(xml)["coverage"] if xml else None, "dep_source": pos in deps,
                "n_text": len(t_items), "n_desc": len(d_items),
                "text_found": sum(found(i, concat, ocr_norm) for i in t_items),
                "desc_found": sum(found(i, concat, ocr_norm) for i in d_items),
                "text_chars": sum(len(i) for i in t_items), "text_char_hits": sum(char_hits(i, concat) for i in t_items),
                "n_ocr_lines": len(ocr_norm),
                "ocr_lines_match": sum(found(ln, xml_concat, t_items + d_items) for ln in ocr_norm),
                "ocr_chars": od.n_chars, "ocr_truncated": od.truncated,
                "xml_chars": xd.n_chars if xd else 0, "xml_truncated": bool(xd and xd.truncated),
                "xml_text_block": xd.text if xd else "", "ocr_text_block": od.text, "sweep": sweep})
    return rows


def ratio(a, b):
    return a / b if b else None


def summarize(rows: list[dict]) -> dict:
    def agg(rs):
        xt = [r for r in rs if r["n_text"] > 0]
        return {"screens": len(rs), "screens_with_xml_text": len(xt),
                "text_item_recall": ratio(sum(r["text_found"] for r in xt), sum(r["n_text"] for r in xt)),
                "text_item_recall_screen_mean": (statistics.mean(r["text_found"] / r["n_text"] for r in xt) if xt else None),
                "desc_item_recall": ratio(sum(r["desc_found"] for r in rs), sum(r["n_desc"] for r in rs)),
                "text_char_recall": ratio(sum(r["text_char_hits"] for r in xt), sum(r["text_chars"] for r in xt)),
                "ocr_line_precision_proxy": ratio(sum(r["ocr_lines_match"] for r in rs if r["has_xml"]),
                                                  sum(r["n_ocr_lines"] for r in rs if r["has_xml"])),
                "ocr_empty_where_xml_text": ratio(sum(r["n_ocr_lines"] == 0 for r in xt), len(xt)),
                "ocr_text_where_no_xml_text": ratio(sum(r["n_ocr_lines"] > 0 for r in rs if r["n_text"] == 0 and r["n_desc"] == 0),
                                                    sum(1 for r in rs if r["n_text"] == 0 and r["n_desc"] == 0)),
                "chars_mean_ocr": statistics.mean(r["ocr_chars"] for r in rs) if rs else None,
                "chars_mean_xml": statistics.mean(r["xml_chars"] for r in rs if r["has_xml"]) if any(r["has_xml"] for r in rs) else None,
                "truncated_ocr": ratio(sum(r["ocr_truncated"] for r in rs), len(rs)),
                "truncated_xml": ratio(sum(r["xml_truncated"] for r in rs if r["has_xml"]), sum(r["has_xml"] for r in rs))}
    out = {"all": agg(rows), "dependency sources": agg([r for r in rows if r["dep_source"]]),
           "no XML": {"screens": sum(not r["has_xml"] for r in rows),
                      "ocr_text_share": ratio(sum(r["n_ocr_lines"] > 0 for r in rows if not r["has_xml"]),
                                              sum(not r["has_xml"] for r in rows))}}
    for lo, hi, name in COV_BUCKETS:
        out[name] = agg([r for r in rows if r["coverage"] is not None and lo <= r["coverage"] < hi])
    sw = {}
    xt = [r for r in rows if r["n_text"] > 0]
    for t in SWEEP:
        sw[str(t)] = {"text_item_recall_substring": ratio(sum(r["sweep"][t]["text_found"] for r in xt), sum(r["n_text"] for r in xt)),
                      "ocr_line_precision_substring": ratio(sum(r["sweep"][t]["lines_match"] for r in rows if r["has_xml"]),
                                                            sum(r["sweep"][t]["lines"] for r in rows if r["has_xml"]))}
    out["min_score sweep"] = sw
    return out


def fmt(x, pct=True):
    if x is None:
        return "—"
    return f"{x:.1%}" if pct else f"{x:.0f}"


def to_md(res: dict) -> str:
    L = ["# OCR quality vs XML (weak reference)", "",
         "Generated by `experiments/ocr_quality.py` (definitions in its docstring). Guidance written before "
         "the results: an engine is usable for the probe if text-item recall is >= 85% "
         "on screens with XML text and >= 80% on dependency-source screens, with <= 1 s per screenshot on the GPU.", ""]
    keys = [("text_item_recall", True), ("text_char_recall", True), ("desc_item_recall", True),
            ("ocr_line_precision_proxy", True), ("ocr_empty_where_xml_text", True), ("ocr_text_where_no_xml_text", True),
            ("chars_mean_ocr", False), ("chars_mean_xml", False), ("truncated_ocr", True), ("truncated_xml", True)]
    for eng, r in res["engines"].items():
        s = r["summary"]
        L += [f"## {eng}", "", f"min_score {r['min_score']}; time per screenshot mean {r['time'].get('mean', 0):.2f} s, "
              f"p95 {r['time'].get('p95', 0):.2f} s; screens without XML: {s['no XML']['screens']} "
              f"(OCR finds text on {fmt(s['no XML']['ocr_text_share'])})", "",
              "| subset | screens | " + " | ".join(k for k, _ in keys) + " |", "|---|---|" + "---|" * len(keys)]
        for sub in ("all", "dependency sources", "cov<0.2", "cov 0.2-0.6", "cov>=0.6"):
            a = s[sub]
            L.append(f"| {sub} | {a['screens']} | " + " | ".join(fmt(a[k], p) for k, p in keys) + " |")
        L += ["", "min_score sweep (substring matching only):", "", "| min_score | text-item recall | line precision proxy |",
              "|---|---|---|"]
        for t, v in s["min_score sweep"].items():
            L.append(f"| {t} | {fmt(v['text_item_recall_substring'])} | {fmt(v['ocr_line_precision_substring'])} |")
        L.append("")
    return "\n".join(L)


def examples_md(rows: list[dict], eng: str, n: int = 30, seed: int = 0) -> str:
    rs = [r for r in rows if r["has_xml"]]
    random.Random(seed).shuffle(rs)
    L = [f"# OCR vs XML: {min(n, len(rs))} random screens ({eng})", "",
         "Check by eye against the screenshot: does OCR read what the screen shows; what does the XML have that is not on "
         "the screen (content-desc labels), and the reverse (text in images / WebViews)?", ""]
    for r in rs[:n]:
        L += [f"## {r['task_id']} · position {r['gold_pos']} · `{r['image_name']}` · coverage {r['coverage']:.2f} · "
              f"text items found {r['text_found']}/{r['n_text']}", "", "XML:", "```", r["xml_text_block"] or "(no visible text)",
              "```", "OCR:", "```", r["ocr_text_block"] or "(no text)", "```", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="configs/datasets/androtmem.yaml")
    ap.add_argument("--ocr", nargs="+", required=True, help="one or more ocr_precompute.py output dirs")
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle", action="store_true")
    ap.add_argument("--out", default="runs/ocr_quality")
    a = ap.parse_args(argv)
    ds = load_yaml(a.dataset)
    samples = get_adapter(ds, {"serve": {}}).load({"limit": a.limit, "seed": a.seed, "shuffle": a.shuffle})
    xml_root = ds.get("xml_root") or ds.get("image_root")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"args": vars(a), "engines": {}}
    for d in a.ocr:
        eng = Path(d).name
        store = OcrStore(d)
        rows = screen_rows(samples, store, xml_root, a.min_score)
        times = []
        for p in Path(d).glob("*.json"):
            if p.name != "summary.json":
                times += [e["t_s"] for e in json.loads(p.read_text())["entries"].values()]
        times.sort()
        res["engines"][eng] = {"dir": d, "meta": store.meta, "min_score": a.min_score, "summary": summarize(rows),
                               "time": {"mean": statistics.mean(times), "p95": times[int(0.95 * (len(times) - 1))]}
                               if times else {}}
        (out / f"examples_{eng}.md").write_text(examples_md(rows, eng))
        with open(out / f"screens_{eng}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({k: v for k, v in r.items() if k not in ("sweep", "xml_text_block", "ocr_text_block")},
                                   ensure_ascii=False) + "\n")
    json.dump(res, open(out / "quality.json", "w"), indent=1, ensure_ascii=False)
    (out / "README.md").write_text(to_md(res))
    print(to_md(res))


if __name__ == "__main__":
    main()
