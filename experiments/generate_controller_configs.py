"""v11 (2026-10-29): run configs of the learned controller on Qwen3-VL-8B, development 200 items, 8K budget.

    python experiments/generate_controller_configs.py            -> configs/runs/v11/{main,ablation,param}/*.yaml (+ lists)

main      L / fixed_batch, L / serial_gate, L / serial_ledger, L / joint on ATM, MMLB, LongDocURL, XL-DocBench
          (tab:mechanism:design; the "H / fixed batch" row is the existing v9 8K text ladder)
ablation  one-factor contrasts of joint (tab:mechanism:components): relevance scorer (residual off), no residual,
          no shared-prefill term, always rewrite, no compact visual candidates - on all four benchmarks
param     one factor at a time around joint (tab:parameters (a)): lambda/lambda0 {0,.25,.5,2,4}, K {1,2,8},
          boundaries {4,16}, beam {4,8,32}, cost-bin {32,128}, compact fraction {.5} - on ATM and MMLB
baselines (2026-10-29) the same-interface adaptations of the comparators (paper tab:mechanisms), no predictor:
          CADOC-adapt = serial_ledger + heuristic; TRACE-adapt = fixed_batch + relevance + native_only;
          Self-GC-adapt = serial_gate + relevance + rehearse - on all four benchmarks; plus ASM (the AndroTMem
          official protocol v3: milestone anchors, single turn per step) and the official v1 full-history reference.
Same serve config, items and evaluation as the v9 Full / 8K text-ladder pair (condition A).
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs/runs/v11"
SERVE = "configs/serve/qwen3vl8b_dev1_v9A_embeds.yaml"
PRED = "runs/controller/pred_qwen3vl8b"
COST = "configs/controller/cost_qwen3vl8b_l40s.json"
BENCH = {  # short name -> (dataset yaml, bench name, policy extras, run extras)
    "atm": ("configs/datasets/androtmem.yaml", "androtmem", {"old": "xml_text"}, {"dataset_overrides": {"protocol": "agent"}}),
    "mmlb": ("configs/datasets/mmlongbench_doc.yaml", "mmlongbench_doc", {"old": "pdf_text", "xml_max_chars": 2000, "keep_cropped": True},
             {"dataset_overrides": {"crop_guard": 5}}),
    "longdocurl": ("configs/datasets/longdocurl.yaml", "longdocurl", {"old": "pdf_text", "xml_max_chars": 2000, "keep_cropped": True},
                   {"dataset_overrides": {"crop_guard": 5}}),
    "xldocbench": ("configs/datasets/xldocbench.yaml", "xldocbench", {"old": "pdf_text", "xml_max_chars": 2000, "keep_cropped": True},
                   {"dataset_overrides": {"crop_guard": 5}}),
}
BASE = {"budget": 8000, "low_water": 0.5, "predictor": PRED, "cost_model": COST, "controller": "joint", "lam": 1.0, "K": 4,
        "boundaries": 8, "beam": 16, "cost_bin": 64, "compact_frac": 0.25}

MAIN = {"fixed": {"controller": "fixed_batch"}, "sgate": {"controller": "serial_gate"},
        "sledger": {"controller": "serial_ledger"}, "joint": {"controller": "joint"}}
ABL = {"rel": {"scorer": "relevance", "residual": False}, "nores": {"residual": False}, "nopre": {"prefill_term": False},
       "always": {"always_rewrite": True}, "nocompact": {"compact_frac": 0.0}}
BASELINES = {"cadoc": ({"controller": "serial_ledger", "scorer": "heuristic"},
                       "CADOC-adapt: cards (text rung) committed when the ledger of read savings covers the rewrite"),
             "trace": ({"controller": "fixed_batch", "scorer": "relevance", "native_only": True},
                       "TRACE-adapt: image-only carrier (thumbnail rung), retirement in relevance (evidence) order"),
             "selfgc": ({"controller": "serial_gate", "scorer": "relevance", "rehearse": True},
                        "Self-GC-adapt: plan (relevance proposal), rehearse on the last reply (NLL under proposed vs seen prompt), commit")}
ASM = {"asm_v3": ({"version": "v3"}, "ASM (AndroTMem official protocol v3): task + milestone anchors emitted at earlier steps, single turn per step"),
       "official_full": ({"version": "v1", "full_history": True}, "official protocol v1 with ALL actions and ALL history screenshots (reference)")}
PARAM = {**{f"lam{str(v).replace('.', 'p')}": {"lam": v} for v in (0.0, 0.25, 0.5, 2.0, 4.0)},
         **{f"K{v}": {"K": v} for v in (1, 2, 8)}, **{f"M{v}": {"boundaries": v} for v in (4, 16)},
         **{f"W{v}": {"beam": v} for v in (4, 8, 32)}, **{f"bin{v}": {"cost_bin": v} for v in (32, 128)},
         "compact50": {"compact_frac": 0.5}}


def write(group: str, bench: str, tag: str, over: dict, comment: str) -> str:
    ds, bname, pextra, rextra = BENCH[bench]
    cfg = {"name": f"v11_{bench}_L_{tag}", "serve": SERVE, "dataset": ds, **rextra, "backend": "openhands", "tool_mode": "native",
           "policy": "hist_learned", "policy_cfg": {**BASE, **pextra, "bench": bname, **over}}
    d = OUT / group
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{bench}_L_{tag}.yaml"
    p.write_text(f"# v11 (2026-10-29): {comment}\n" + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return str(p.relative_to(ROOT))


def write_baseline(bench: str, tag: str, over: dict, comment: str) -> str:
    ds, bname, pextra, rextra = BENCH[bench]
    pcfg = {k: v for k, v in BASE.items() if k not in ("predictor", "boundaries", "beam", "cost_bin")}
    cfg = {"name": f"v11_{bench}_X_{tag}", "serve": SERVE, "dataset": ds, **rextra, "backend": "openhands", "tool_mode": "native",
           "policy": "hist_learned", "policy_cfg": {**pcfg, **pextra, "bench": bname, **over}}
    d = OUT / "baselines"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{bench}_X_{tag}.yaml"
    p.write_text(f"# v11 baselines (2026-10-29): {comment}; Qwen3-VL-8B dev 200, 8K, same shell and cost model as the learned controller\n"
                 + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return str(p.relative_to(ROOT))


def write_asm(tag: str, pcfg: dict, comment: str) -> str:
    cfg = {"name": f"v11_atm_X_{tag}", "serve": SERVE, "dataset": "configs/datasets/androtmem.yaml",
           "dataset_overrides": {"protocol": "official"}, "backend": "minimal", "policy": "androtmem_official",
           "policy_cfg": pcfg, "tool_mode": "text"}
    d = OUT / "baselines"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"atm_X_{tag}.yaml"
    p.write_text(f"# v11 baselines (2026-10-29): {comment}; Qwen3-VL-8B dev 200 under the v9A serve\n"
                 + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    return str(p.relative_to(ROOT))


def main():
    lists = {}
    for bench in ("longdocurl", "mmlb", "xldocbench"):
        for tag, (over, comment) in BASELINES.items():
            lists.setdefault("baselines_docs", []).append(write_baseline(bench, tag, over, comment))
    for tag, (over, comment) in BASELINES.items():
        lists.setdefault("baselines_atm", []).append(write_baseline("atm", tag, over, comment))
    for tag, (pcfg, comment) in ASM.items():
        lists.setdefault("baselines_atm", []).append(write_asm(tag, pcfg, comment))
    for bench in ("longdocurl", "mmlb", "xldocbench", "atm"):   # short document runs first (early interface check)
        for tag, over in MAIN.items():
            lists.setdefault("main", []).append(write("main", bench, tag, over, f"learned controller, {over['controller']}, Qwen3-VL-8B dev 200, 8K"))
        for tag, over in ABL.items():
            lists.setdefault("ablation", []).append(write("ablation", bench, tag, over, f"joint controller with one component changed: {over}"))
    for bench in ("mmlb", "atm"):
        for tag, over in PARAM.items():
            lists.setdefault(f"param_{bench}", []).append(write("param", bench, tag, over, f"joint controller, one parameter changed: {over}"))
    for k, v in lists.items():
        (OUT / f"{k}.list").write_text("\n".join(v) + "\n")
        print(k, len(v))


if __name__ == "__main__":
    main()
