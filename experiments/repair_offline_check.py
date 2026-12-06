import json, glob, sys, collections
sys.path.insert(0, ".")
from vagent.core.repair import repair_response
from vagent.profiling.recorder import iter_requests
import itertools
from openhands.sdk.llm.mixins.fn_call_converter import FN_REGEX_PATTERN, FN_PARAM_REGEX_PATTERN
import re
for p in ["v10_gemma3_atm_b8k", "v10_kimivl_longdocurl_kc", "v10_glm46v_atm_b8k", "v10_gemma3_mmlb_kc"]:
    r = sorted(glob.glob(f"runs/{p}_*"))[-1]
    c = collections.Counter()
    for x in itertools.islice(iter_requests(r), 800):
        if x.get("row", {}).get("usage_id", "agent") != "agent" and "usage_id" in x.get("row", {}): continue
        resp = x.get("response")
        if not resp: continue
        new, n = repair_response(resp, x["request"])
        msg0 = resp["choices"][0]["message"]; msg1 = new["choices"][0]["message"]
        def ok(m):
            if m.get("tool_calls"):
                try: return all("<arg_" not in t["function"]["arguments"] for t in m["tool_calls"])
                except Exception: return False
            t = m.get("content") or ""
            if "<function=" in t and not t.rstrip().endswith("</function>"):
                t = t + "</function>"            # what the SDK does for the stop-word-truncated call
            fm = re.search(FN_REGEX_PATTERN, t, re.DOTALL)
            if not fm: return False
            ps = dict(re.findall(FN_PARAM_REGEX_PATTERN, fm.group(2), re.DOTALL))
            need = {"act": ["action"], "view_pages": ["pages"], "finish": ["answer"], "search_text": ["query"], "crop_region": ["page", "bbox"]}.get(fm.group(1), [])
            return all(k in ps for k in need)
        c["n"] += 1; c["repaired"] += bool(n); c["ok_before"] += ok(msg0); c["ok_after"] += ok(msg1)
    print(p, dict(c))
