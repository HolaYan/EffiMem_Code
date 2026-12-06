"""Comparator table (paper tab:supp:comparators, 2026-10-30): quality and per-task prompt / uncached tokens of every 8K arm on
Qwen3-VL-8B dev 200. Costs sum all reader calls of the method (incl. Self-GC rehearsal), excluding the scoring extractor.
Memory tokens per call (the paper's token cost, 10-30) = history screenshots/pages + their text replacements + injected memory,
i.e. what a memory method manages; system prompt, tool schema, task, current observation, past actions and tool results are excluded.
Run from the repo root on a compute node: .venv/bin/python experiments/comparator_costs.py"""
import json, glob, sys
import pandas as pd
ARMS = [("Full", "v9_{d}_A_full"), ("InPlace-H", "v9_{d}_A_method_kc"), ("FIFO", "v10_{d}_A_fifo_b8k"),
        ("Thumb-value", "v10_{d}_A_thumb_value_b8k"), ("Thumb-recent", "v10_{d}_A_thumb_recent_b8k"),
        ("CADOC", "v11_{d}_X_cadoc"), ("TRACE", "v11_{d}_X_trace"), ("Self-GC", "v11_{d}_X_selfgc")]
ATM = {"Full": "v9_atm_A_full", "InPlace-H": "v9_atm_A_method_b8k", "FIFO": "v10_atm_A_fifo_b8k",
       "Thumb-value": "v10_atm_A_thumb_value_b8k", "Thumb-recent": "v10_atm_A_thumb_recent_b8k",
       "CADOC": "v11_atm_X_cadoc", "TRACE": "v11_atm_X_trace", "Self-GC": "v11_atm_X_selfgc"}
out = []
for d in ["mmlb", "longdocurl", "xldocbench", "atm"]:
    for name, pat in ARMS:
        p = ATM[name] if d == "atm" else pat.format(d=d)
        runs = sorted(r for r in glob.glob(f"runs/{p}_*") if glob.os.path.exists(r + "/summary.json"))
        if not runs:
            out.append((d, name, None)); continue
        r = runs[-1]
        s = json.load(open(r + "/summary.json")); m = s["accuracy"].get("scores_json_metrics", {})
        q = m.get("tcr_first_finish", m.get("acc"))
        c = pd.read_parquet(r + "/calls.parquet", columns=["episode_id", "usage_id", "prompt_tokens", "cached_tokens", "completion_tokens",
                                                           "seg_tokens.hist_image", "seg_tokens.hist_text_obs", "seg_tokens.memory_injected"])
        c = c.fillna(0)
        c["unc"] = c.prompt_tokens - c.cached_tokens
        n = s["n_episodes"]
        c = c[c.usage_id != "eval_extractor"]   # scoring cost is not the method's
        ag = c[c.usage_id == "agent"]; ax = c[c.usage_id != "agent"]
        serve = json.load(open(r + "/manifest.json")).get("serve", {})
        mem = ag["seg_tokens.hist_image"] + ag["seg_tokens.hist_text_obs"] + ag["seg_tokens.memory_injected"]
        out.append((d, name, dict(run=r.split("/")[-1], q=q, n=n, calls=len(ag), mem=mem.mean(),
                                  prompt_k=c.prompt_tokens.sum() / n / 1e3, unc_k=c.unc.sum() / n / 1e3,
                                  aux_prompt_k=ax.prompt_tokens.sum() / n / 1e3, aux_usage=sorted(ax.usage_id.unique().tolist()),
                                  out_k=c.completion_tokens.sum() / n / 1e3, mean_prompt=ag.prompt_tokens.mean(),
                                  serve=str(serve.get("model", ""))[-30:] + " " + str((serve.get("args") or {}).get("gpu-memory-utilization", ""))))) 
for d, name, x in out:
    if x is None:
        print(f"{d:11s} {name:13s} --"); continue
    print(f"{d:11s} {name:13s} mem/call={x['mem']:8.1f} q={x["q"]:.6f} n={x['n']} calls={x['calls']:5d} promptK/task={x['prompt_k']:7.1f} uncK/task={x['unc_k']:6.1f} auxK={x['aux_prompt_k']:5.1f} {x['aux_usage']} outK={x['out_k']:.2f} meanprompt={x['mean_prompt']:.0f} | {x['serve']}")
