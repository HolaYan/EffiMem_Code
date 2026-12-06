"""Step probes: compare context policies on identical histories.

End-to-end runs fork: one different model output changes every later prompt, so two configs (or two
runs of the same config) end up on different trajectories. A probe pins the trajectory, so the only
difference between configs is what the context policy keeps. Both modes work by deciding, in the
egress proxy, which response the *harness* receives; the harness (OpenHands) and the policy run
unchanged, so the prompts are exactly what a real run would send.

probe.mode = teacher          (AndroTMem / ReplayEnv)
    Every step the model is called for real; its action is recorded for scoring, but the harness
    receives the *gold* action instead (content dropped), so every history holds gold actions and
    gold screenshots. Malformed replies are scored as ERROR and the trajectory still advances.
    Calls to other offered tools (e.g. `recall`) pass through unchanged.
    probe.steps = last: only the last gold step is answered by the model; earlier steps get the gold
    action with no model call (the final-FINISH probe, one call per task).

probe.mode = replay_prefix    (doc datasets; any deterministic env)
    The harness gets the source run's recorded responses for the first T-1 calls of the episode (no
    model call), then the model answers call T (the call that submitted the answer in the source run)
    on the policy's view of the replayed history. If it calls a different tool instead of answering,
    that is recorded (`wanted_tool`) and, after `extra_calls` more real calls, the episode is closed
    with an empty answer.

    probe: {mode: replay_prefix, source_run: runs/<noop run id>, extra_calls: 0, finish_tool: finish}
"""
from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from typing import Any

from vagent.profiling.recorder import load_request


class ProbeScript:
    mode = "base"

    def __init__(self):
        self._lock = threading.Lock()
        self.stats: dict[str, Any] = {"mode": self.mode}

    def before(self, req: dict) -> dict | None:
        return None

    def after(self, req: dict, resp: dict) -> dict:
        return resp

    def summary(self) -> dict:
        with self._lock:
            return dict(self.stats)


def _tool_names(req: dict) -> set[str]:
    return {(t.get("function") or {}).get("name") for t in req.get("tools") or []}


def _message(resp: dict) -> dict:
    return ((resp.get("choices") or [{}])[0].get("message")) or {}


def _with_message(resp: dict, msg: dict) -> dict:
    out = copy.deepcopy(resp)
    ch = (out.get("choices") or [{}])[0]
    ch["message"] = msg
    ch["finish_reason"] = "tool_calls" if msg.get("tool_calls") else "stop"
    out["choices"] = [ch]
    return out


def _call(name: str, args: dict, call_id: str) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


# ---- teacher forcing ----------------------------------------------------------------------------
class TeacherForcingScript(ProbeScript):
    mode = "teacher"

    def __init__(self, env, act_tool: str = "act", steps: str = "all"):
        super().__init__()
        if not hasattr(env, "gold_act_args"):
            raise ValueError("probe.mode=teacher needs a replay env with gold actions (AndroTMem)")
        if steps not in ("all", "last"):
            raise ValueError(f"probe.steps must be all | last, got {steps!r}")
        self.env = env
        self.act_tool = act_tool
        self.steps = steps
        env.probe_teacher = True
        self._n = 0
        self.stats.update({"n_forced": 0, "n_format_error": 0, "n_passthrough": 0, "passthrough_tools": {},
                           "n_canned": 0})

    def before(self, req: dict) -> dict | None:
        # steps: last (2026-10-25) - only the last gold step is answered by the model; every earlier step gets
        # the gold action without a model call (recorded as its own prediction, so only the last step's score
        # is informative). 200 model calls per config instead of ~6.8K: the final-FINISH probe.
        if self.steps != "last" or self.env.cursor >= len(self.env.steps) - 1:
            return None
        gold = self.env.gold_act_args()
        self.env.probe_prediction = dict(gold)
        self._n += 1
        with self._lock:
            self.stats["n_canned"] += 1
        return {"id": f"probe-canned-{self._n}", "object": "chat.completion", "model": "probe",
                "choices": [{"index": 0, "message": _call(self.act_tool, gold, f"probe_{self._n}"),
                             "finish_reason": "tool_calls"}]}

    def after(self, req: dict, resp: dict) -> dict:
        msg = _message(resp)
        calls = msg.get("tool_calls") or []
        names = [(c.get("function") or {}).get("name") for c in calls]
        offered = _tool_names(req)
        # a single call to another offered tool (recall, ...): the policy's own mechanism, let it run
        if len(calls) == 1 and names[0] != self.act_tool and names[0] in offered:
            with self._lock:
                self.stats["n_passthrough"] += 1
                pt = self.stats["passthrough_tools"]
                pt[names[0]] = pt.get(names[0], 0) + 1
            return resp
        pred: dict | None = None
        if calls and names[0] == self.act_tool:
            try:
                args = json.loads((calls[0].get("function") or {}).get("arguments") or "{}")
                if isinstance(args, dict) and args.get("action"):
                    pred = args
            except Exception:
                pred = None
        if pred is None:
            pred = {"action": "ERROR", "_error": "probe: no valid act call in the model reply"}
            with self._lock:
                self.stats["n_format_error"] += 1
        self.env.probe_prediction = pred
        self._n += 1
        with self._lock:
            self.stats["n_forced"] += 1
        call_id = (calls[0].get("id") if calls else None) or f"probe_{self._n}"
        return _with_message(resp, _call(self.act_tool, self.env.gold_act_args(), call_id))


# ---- prefix replay ------------------------------------------------------------------------------
def load_source_episode(source_run: str | Path, episode_id: str) -> tuple[list[dict], dict]:
    """Recorded agent responses of one episode, in call order, plus its episode record."""
    run_dir = Path(source_run)
    rows = []
    with open(run_dir / "calls.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("episode_id") == episode_id and r.get("usage_id") == "agent":
                rows.append(r)
    rows.sort(key=lambda r: r["t_start"])
    responses = []
    for r in rows:
        rec = load_request(run_dir, r["call_id"], episode_id)
        if rec is None:
            raise FileNotFoundError(f"{r['call_id']} not recorded in {run_dir}: the source run must have profiling.save_requests=true")
        responses.append(rec["response"])
    ep_path = run_dir / "episodes" / f"{_safe(episode_id)}.json"
    episode = json.load(open(ep_path)) if ep_path.exists() else {}
    return responses, episode


def _safe(s: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(s))


class PrefixReplayScript(ProbeScript):
    mode = "replay_prefix"

    def __init__(self, responses: list[dict], finish_tool: str = "finish", extra_calls: int = 0,
                 source_episode: dict | None = None):
        super().__init__()
        if not responses:
            raise ValueError("probe: source episode has no recorded agent calls")
        last = _message(responses[-1]).get("tool_calls") or []
        if not last or (last[0].get("function") or {}).get("name") != finish_tool:
            raise ValueError(f"probe: source episode did not end with a `{finish_tool}` call "
                             f"(terminated_by={(source_episode or {}).get('terminated_by')}); not probed")
        self.prefix = responses[:-1]
        self.finish_tool = finish_tool
        self.extra_calls = int(extra_calls)
        self._i = 0
        self._real = 0
        self.stats.update({"n_replayed": 0, "n_model_calls": 0, "answered": False, "wanted_tool": None,
                           "source_prediction": (source_episode or {}).get("prediction")})

    def before(self, req: dict) -> dict | None:
        with self._lock:
            if self._i < len(self.prefix):
                resp = self.prefix[self._i]
                self._i += 1
                self.stats["n_replayed"] += 1
                return copy.deepcopy(resp)
            if self._real > self.extra_calls:
                # budget spent and still no answer: close the episode with an empty answer, no model call
                self.stats["closed_without_answer"] = True
                return {"id": "probe-close", "object": "chat.completion", "model": "probe",
                        "choices": [{"index": 0, "message": _call(self.finish_tool, {"answer": ""}, "probe_close"),
                                     "finish_reason": "tool_calls"}]}
        return None

    def after(self, req: dict, resp: dict) -> dict:
        calls = _message(resp).get("tool_calls") or []
        name = (calls[0].get("function") or {}).get("name") if calls else None
        with self._lock:
            self._real += 1
            self.stats["n_model_calls"] += 1
            if name == self.finish_tool:
                self.stats["answered"] = True
            elif self.stats["wanted_tool"] is None:
                self.stats["wanted_tool"] = name or "(no tool call)"
        return resp


def make_script(probe_cfg: dict, env, sample=None, episode_id: str | None = None) -> ProbeScript:
    mode = (probe_cfg or {}).get("mode")
    if mode == "teacher":
        return TeacherForcingScript(env, act_tool=probe_cfg.get("act_tool", "act"),
                                    steps=probe_cfg.get("steps", "all"))
    if mode == "replay_prefix":
        src = probe_cfg.get("source_run")
        if not src:
            raise ValueError("probe.mode=replay_prefix needs probe.source_run")
        responses, ep = load_source_episode(src, episode_id or env.episode_id)
        return PrefixReplayScript(responses, finish_tool=probe_cfg.get("finish_tool", "finish"),
                                  extra_calls=probe_cfg.get("extra_calls", 0), source_episode=ep)
    raise ValueError(f"unknown probe.mode {mode!r}; expected teacher | replay_prefix")
