"""Run-level health summary (docs/agent-runtime-architecture.md §6.3): written into scores.json next to accuracy."""
from __future__ import annotations

from collections import Counter

import numpy as np

from vagent.core.types import Category as C


def overhead_shape(calls: list[dict]) -> dict:
    """template_overhead should be ~ a * n_messages + b; large residuals => misattribution."""
    pts = [(c.get("n_messages"), c.get(f"seg_tokens.{C.TEMPLATE_OVERHEAD}")) for c in calls
           if c.get("n_messages") is not None and c.get(f"seg_tokens.{C.TEMPLATE_OVERHEAD}") is not None]
    if len(pts) < 3 or len({p[0] for p in pts}) < 2:
        return {"n": len(pts), "flag": False}
    x = np.array([p[0] for p in pts], float)
    y = np.array([p[1] for p in pts], float)
    a, b = np.polyfit(x, y, 1)
    resid = y - (a * x + b)
    max_abs = float(np.max(np.abs(resid)))
    tol = max(8.0, 0.05 * float(np.mean(np.abs(y))) if len(y) else 8.0)
    return {"n": len(pts), "a": float(a), "b": float(b), "max_abs_residual": max_abs, "tol": tol,
            "flag": bool(max_abs > tol)}


def summarize(calls: list[dict], episodes: list[dict]) -> dict:
    agent = [c for c in calls if c.get("usage_id") == "agent"]
    flags = Counter()
    for c in agent:
        for f in (c.get("flags") or "").split(","):
            if f:
                flags[f] += 1
    tot = sum((c.get("ledger_total") or 0) for c in agent)
    un_img = sum(c.get(f"seg_tokens.{C.UNMATCHED_IMAGE}", 0) or 0 for c in agent)
    un_txt = sum(c.get(f"seg_tokens.{C.UNMATCHED_TEXT}", 0) or 0 for c in agent)
    harness = sum(c.get(f"seg_tokens.{C.HARNESS_INJECTED}", 0) or 0 for c in agent)
    errs = [c["ledger_error"] for c in agent if c.get("ledger_error") is not None]
    prompt = sum((c.get("prompt_tokens") or 0) for c in agent)
    cached = sum((c.get("cached_tokens") or 0) for c in agent)
    per_ep: dict[str, list] = {}
    for c in agent:
        per_ep.setdefault(c["episode_id"], []).append(c)
    shapes = {e: overhead_shape(cs) for e, cs in per_ep.items()}
    term = Counter(ep.get("terminated_by") or "?" for ep in episodes)
    return {
        "n_agent_calls": len(agent),
        "n_calls_flagged": sum(1 for c in agent if c.get("flags")),
        "flags": dict(flags),
        "unmatched_share": (un_img + un_txt) / tot if tot else 0.0,
        "unmatched_image_tokens": un_img, "unmatched_text_tokens": un_txt,
        "harness_injected_share": harness / tot if tot else 0.0,
        "resized_image_n": int(sum(c.get("resized_image_n") or 0 for c in agent)),
        "ledger_error_p50": float(np.percentile(errs, 50)) if errs else None,
        "ledger_error_p99": float(np.percentile(errs, 99)) if errs else None,
        "ledger_error_max": float(max(errs)) if errs else None,
        "cached_tokens_reported": any(c.get("cached_tokens") is not None for c in agent),
        "prefix_cache_hit_rate": cached / prompt if prompt else None,
        "logical_prompt_tokens": prompt, "computed_prompt_tokens": prompt - cached,
        "tool_call_parse_fail_rate": (sum(1 for c in agent if c.get("tool_call_ok") is False) /
                                      max(1, sum(1 for c in agent if c.get("tool_call_ok") is not None))),
        "overhead_shape_flagged_episodes": sorted(e for e, s in shapes.items() if s.get("flag")),
        "terminated_by": dict(term),
        "context_overflow_rate": term.get("context_overflow", 0) / max(1, len(episodes)),
        "format_errors": int(sum(ep.get("n_format_errors") or 0 for ep in episodes)),
        # share of ALL LLM calls (agent + auxiliary) that did not get a 200: a run talking to a dead or
        # foreign server "completes" with every call failed (2026-10-08: a 32B job got 404 on all 600)
        "call_error_share": (sum(1 for c in calls if c.get("http_status") not in (200, None) or
                                 (c.get("error") and c.get("prompt_tokens") is None)) / len(calls)) if calls else 0.0,
    }
