#!/usr/bin/env python
"""Healthcheck for a (model, vLLM version, serve config) combo — run after every change (docs/agent-runtime-architecture.md §3).

    python scripts/healthcheck.py --serve configs/serve/qwen3vl8b_dev.yaml [--counter approx]

Checks (all traffic through the egress proxy, same as real runs):
  1. multi-image requests (N = 1, 8, 32, 64; capped by limit_mm_per_prompt) succeed
  2. prefix cache works: a 2nd turn that appends one image reports cached_tokens > 0
  3. tool-call parse rate over 20 requests
  4. ledger total vs vLLM prompt_tokens: max error < 1%
  5. canary episode through the OpenHands backend: file:// URLs pass through LiteLLM unchanged
     (all images matched by ID), nothing unmatched, ledger error < 1%
Any failure => do not use this configuration for real runs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vagent.config import REPO_ROOT, RUN_DEFAULTS, _deep_merge, load_yaml, replica_urls  # noqa: E402
from vagent.core.llm import EgressProxy  # noqa: E402
from vagent.core.vision import file_url  # noqa: E402
from vagent.profiling.counters import build_counter  # noqa: E402
from vagent.profiling.ledger import PromptLedger  # noqa: E402
from vagent.profiling.recorder import Recorder  # noqa: E402

TOOL = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}}]


def synth_images(d: Path, n: int) -> list[str]:
    out = []
    for i in range(n):
        p = d / f"hc_{i:03d}.png"
        if not p.exists():
            im = Image.new("RGB", (640 + 16 * (i % 5), 480), ((37 * i) % 255, (91 * i) % 255, (53 * i) % 255))
            ImageDraw.Draw(im).text((20, 20), f"image {i}", fill=(255, 255, 255))
            im.save(p)
        out.append(file_url(p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", required=True)
    ap.add_argument("--counter", default="hf", choices=["hf", "approx"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    serve = load_yaml(a.serve)
    served = serve.get("served_model_name") or serve["model"]
    out = Path(a.out or REPO_ROOT / "runs" / f"healthcheck_{served}_{time.strftime('%Y%m%d-%H%M%S')}")
    rec = Recorder(out)
    counter = build_counter({"type": a.counter}, serve)
    ledger = PromptLedger(counter, error_threshold=0.01)
    proxy = EgressProxy(replica_urls(serve), served, rec, ledger,
                        sampling={"temperature": 0.0, "max_tokens": 64, "seed": 0}).start()
    imgs = synth_images(out / "media", 64)
    report: dict = {"serve": a.serve, "model": served, "counter": counter.describe(), "checks": {}}

    def post(eid, body):
        r = httpx.post(proxy.url_for(eid) + "/chat/completions", json={"model": served, **body}, timeout=600)
        return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text)

    try:
        # 1 multi-image
        limit = (serve.get("limit_mm_per_prompt") or {}).get("image", 64)
        res = {}
        for n in [k for k in (1, 8, 32, 64) if k <= limit]:
            content = [{"type": "image_url", "image_url": {"url": u}} for u in imgs[:n]]
            content.append({"type": "text", "text": f"How many images are there? ({n})"})
            st, _ = post(f"hc_multi_{n}", {"messages": [{"role": "user", "content": content}]})
            res[n] = st
        report["checks"]["multi_image"] = {"status": res, "pass": all(v == 200 for v in res.values())}

        # 2 prefix cache
        base = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": imgs[0]}},
                                             {"type": "text", "text": "Describe this image in one word."}]}]
        post("hc_prefix", {"messages": base})
        turn2 = base + [{"role": "assistant", "content": "Color."},
                        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": imgs[1]}},
                                                     {"type": "text", "text": "And this one?"}]}]
        st, resp = post("hc_prefix", {"messages": turn2})
        cached = ((resp.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") if isinstance(resp, dict) else None
        report["checks"]["prefix_cache"] = {"cached_tokens_turn2": cached, "pass": bool(cached and cached > 0),
                                            "hint": "needs --enable-prefix-caching and --enable-prompt-tokens-details"}

        # 3 tool calls
        ok = 0
        for i in range(20):
            st, resp = post(f"hc_tool_{i}", {"messages": [{"role": "user", "content": f"What's the weather in city #{i} (Paris)? Use the tool."}],
                                             "tools": TOOL})
            try:
                tc = resp["choices"][0]["message"]["tool_calls"][0]["function"]
                json.loads(tc["arguments"])
                ok += tc["name"] == "get_weather"
            except Exception:
                pass
        report["checks"]["tool_calls"] = {"parse_rate": ok / 20, "pass": ok / 20 >= 0.9}

        # 4 ledger vs server
        calls = rec.load_calls()
        errs = [c["ledger_error"] for c in calls if c.get("ledger_error") is not None]
        report["checks"]["ledger_error"] = {"max": max(errs) if errs else None, "n": len(errs),
                                            "pass": bool(errs) and max(errs) < 0.01}
    finally:
        proxy.stop()
        rec.finalize_calls()

    # 5 canary through the OpenHands backend (real runner path)
    from vagent.runner import run
    cfg = _deep_merge(RUN_DEFAULTS, {"name": "healthcheck_canary", "serve": serve, "dataset": {"name": "canary"},
                                     "backend": "openhands", "policy": "noop", "counter": {"type": a.counter},
                                     "output_root": str(out), "concurrency_per_replica": 1,
                                     "profiling": {"scrape_metrics": False}})
    try:
        run_dir = run(cfg)
        cc = [c for c in Recorder(run_dir).load_calls() if c.get("usage_id") == "agent"]
        by_id = all(set((c.get("image_match") or "id").split(",")) <= {"id", ""} for c in cc)
        unmatched = sum((c.get("unmatched_image_n") or 0) + (c.get("unmatched_text_tokens") or 0) for c in cc)
        err = max((c.get("ledger_error") or 0) for c in cc) if cc else None
        report["checks"]["canary_openhands"] = {"calls": len(cc), "images_matched_by_id": by_id, "unmatched": unmatched,
                                                "ledger_error_max": err, "run_dir": str(run_dir),
                                                "pass": bool(cc) and by_id and unmatched == 0 and err is not None and err < 0.01}
    except Exception as e:
        report["checks"]["canary_openhands"] = {"pass": False, "error": repr(e)[:500]}

    report["pass"] = all(c.get("pass") for c in report["checks"].values())
    (out / "healthcheck.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
