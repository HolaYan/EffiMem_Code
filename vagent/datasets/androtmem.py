"""AndroTMem-Bench (P0), offline replay. Scored with the official AMS / TCR code (third_party).

protocol (dataset cfg):
  official : AndroTMem v1 prompting (system prompt + [screenshot, task + last-3 action history]),
             single-turn per step, JSON text output parsed by the official parser. Use with
             backend=minimal, policy=androtmem_official, tool_mode=text. For number alignment.
  agent    : multi-turn agent with the `act` tool and full history (NoOp). Our long-horizon setting.
"""
from __future__ import annotations

import contextlib
import io
import json

from vagent.core.action_space import CoordinateMapper
from vagent.core.prompts import GUI_AGENT
from vagent.core.types import ToolCall
from vagent.datasets.base import DatasetAdapter, Sample, ScoreContext, read_json_any
from vagent.envs.replay_env import ReplayEnv
from vagent.eval.androtmem_tcr import task_success


class AndroTMemAdapter(DatasetAdapter):
    name = "androtmem"
    kind = "app"
    verified = False

    def __init__(self, cfg, run_cfg):
        super().__init__(cfg, run_cfg)
        self.protocol = cfg.get("protocol", "agent")
        self.mapper = CoordinateMapper.from_serve_cfg(run_cfg.get("serve", {}))
        if self.protocol == "official":
            self.mapper = CoordinateMapper(system="rel1000")  # the official prompt asks for 0-1000
            want = {"backend": "minimal", "policy": "androtmem_official", "tool_mode": "text"}
            self.official_version = (run_cfg.get("policy_cfg") or {}).get("version", "v1")
            bad = {k: run_cfg.get(k) for k, v in want.items() if run_cfg.get(k) != v}
            if bad:
                raise ValueError(f"androtmem protocol=official requires {want}; got {bad}")
        self._tasks: list[dict] | None = None

    def load_all(self):
        if self._tasks is None:
            self._tasks = read_json_any(self.cfg["gt_file"])
        return [Sample(id=str(t["task_id"]), data=t) for t in self._tasks]

    def make_env(self, sample, episode_id, registry, media_dir):
        env = ReplayEnv(episode_id, registry, media_dir, sample.data, self.cfg["image_root"], self.mapper,
                        include_xml=self.cfg.get("include_xml", False), xml_root=self.cfg.get("xml_root"),
                        history_source=self.cfg.get("history_source", "predicted"))
        env.system_prompt = self.cfg.get("system_prompt", GUI_AGENT)
        env.info.update({"sample_id": sample.id, "dataset": self.name})
        if self.protocol == "official":
            from vagent.eval.third_party import androtmem_parse

            def parse(content: str) -> ToolCall:
                pred = androtmem_parse(content, version=self.official_version)
                act = dict(pred.get("action") or {})
                if pred.get("error"):
                    act["_error"] = str(pred["error"])
                return ToolCall("act", act)  # official: parse failures become an ERROR action, never a retry
            env.text_parser = parse
        return env

    def cluster_of(self, sample):
        return str(sample.data.get("task_id") or sample.id).split("__")[0]  # variants _01/_02 share the UUID

    def max_steps(self, sample, default):
        n = len(sample.data.get("steps", []))
        return n + 2 if self.protocol == "official" else max(default, 2 * n + 5)

    def length_of(self, sample):
        return len(sample.data.get("steps", []))

    def score(self, episodes: list[dict], ctx: ScoreContext) -> dict:
        from vagent.eval.third_party import androtmem

        sc = androtmem().scorer
        pred_file = ctx.run_dir / "predictions_androtmem.jsonl"
        with open(pred_file, "w") as f:
            for ep in episodes:
                for r in ep.get("prediction") or []:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # official report, verbatim
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            sc.evaluate_agent(str(pred_file), self.cfg["gt_file"])
        (ctx.run_dir / "androtmem_official_report.txt").write_text(buf.getvalue())
        # same step scores, per episode (official step scorer); task success under both termination
        # semantics (vagent/eval/androtmem_tcr.py): `first_finish` = the agent's first FINISH ends the
        # episode (primary since 2026-10-26), `official` = replay to the end, early FINISH not penalised.
        # The official report above is always the official rule.
        protocol = self.cfg.get("tcr_protocol", "first_finish")
        pred_data, _ = sc.load_predictions(str(pred_file))
        by_tid = {str(ep["sample_id"]): ep for ep in episodes}
        g_steps = g_sum = g_tasks = g_tcr = g_off = g_ff = 0
        for t in sc.load_ground_truth(self.cfg["gt_file"]):
            tid = str(t["task_id"])
            if tid not in by_tid:
                continue
            steps = t.get("steps", [])
            step_scores = {}
            for st in steps:
                sid = str(st["step_index"])
                pr = pred_data.get(tid, {}).get(sid, {})
                s = sc.calculate_step_score(pr.get("action") if isinstance(pr, dict) else pr, st)
                step_scores[sid] = s
            ep = by_tid[tid]
            ep["step_scores"] = step_scores
            ep.update(task_success(steps, step_scores, pred_data.get(tid, {}), sc, protocol))
            ep["ams"] = sum(step_scores.values()) / max(len(step_scores), 1)
            ep["linked_steps"] = [str(st["step_index"]) for st in steps if (st.get("extra_info") or {}).get("links")]
            g_tasks += 1
            g_tcr += ep["score"]
            g_off += ep["score_official"]
            g_ff += ep["score_first_finish"]
            g_steps += len(step_scores)
            g_sum += sum(step_scores.values())
        div = max(g_tasks, 1)
        return {"ams": g_sum / g_steps if g_steps else 0.0, "tcr": g_tcr / div, "tcr_official": g_off / div,
                "tcr_first_finish": g_ff / div, "tcr_protocol": protocol,
                "n_tasks": g_tasks, "n_steps": g_steps, "protocol": self.protocol}
