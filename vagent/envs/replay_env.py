"""ReplayEnv: offline trajectory replay (docs/agent-runtime-architecture.md §5.4), AndroTMem-Bench format.

Observations are always the gold screenshots (the env advances along the gold trajectory after
every `act`). The agent's history contains its *own* predicted actions (history_source=predicted,
matching AndroTMem's official protocol: not teacher-forced). history_source=gold additionally
reveals the reference action in the tool result.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from PIL import Image

from vagent.core.action_space import CoordinateMapper
from vagent.core.types import Kind, Observation, ToolSpec
from vagent.envs.base import Env

ANDROTMEM_ACTIONS = ["tap", "text", "need_feedback", "long_press", "swipe", "swipe_two_points", "wait",
                     "FINISH", "open_app", "capture_screen", "home", "back"]

# Coordinates accept a bare number or an [x, y] pair: smaller models often emit x=[x, y]
# (observed in the 2026-10-01 agent run); the pair is unpacked in record_action.
_COORD = {"anyOf": [{"type": "number"},
                    {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}]}
ACT_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "description": "One of: " + ", ".join(ANDROTMEM_ACTIONS)},
        "x": {**_COORD, "description": "0-1000, tap/long_press target or swipe_two_points start"},
        "y": {**_COORD},
        "value": {"type": "string", "description": "text to input / feedback / app name"},
        "x_end": {**_COORD}, "y_end": {**_COORD},
        "direction": {"type": "string", "description": "up|down|left|right (swipe)"},
        "distance": {"type": "string", "description": "long|medium|short (swipe)"},
    },
    "required": ["action"],
}

FORMAT_FEEDBACK_ACT = ('Your previous reply did not contain a valid tool call. There is only ONE tool, '
                       'named `act`; put the action in its arguments, e.g. {"action": "tap", "x": 500, "y": 300} '
                       'or {"action": "open_app", "value": "Settings"}. Never use an action name as the tool name.')

ERROR_ACTION = {"action": "ERROR", "x": 0, "y": 0, "value": "", "x_end": 0, "y_end": 0, "direction": "", "distance": ""}


class ReplayEnv(Env):
    format_feedback = FORMAT_FEEDBACK_ACT    # backends use this instead of the generic feedback
    injected_texts = (FORMAT_FEEDBACK_ACT,)  # runner adds it to the episode's declared texts

    def __init__(self, episode_id, registry, media_dir, task: dict, image_root: str | Path,
                 mapper: CoordinateMapper, include_xml: bool = False, xml_root: str | Path | None = None,
                 history_source: str = "predicted"):
        super().__init__(episode_id, registry, media_dir)
        self.task = task
        self.task_id = str(task.get("task_id", ""))
        self.instruction = task.get("instruction_en") or task.get("instruction", "")
        self.steps = [s for s in task.get("steps", []) if s.get("step_index") is not None]
        self.image_root = Path(image_root)
        self.xml_root = Path(xml_root) if xml_root else self.image_root
        self.mapper = mapper
        self.include_xml = include_xml
        self.history_source = history_source
        # step-probe (teacher forcing, vagent.eval.probe): the proxy hands the harness the gold action
        # and parks the model's own prediction here; _t_act records that one for scoring.
        self.probe_teacher = False
        self.probe_prediction: dict | None = None
        self.cursor = 0
        self.records: list[dict] = []         # AndroTMem prediction-file records
        self.pixel_history: list[dict] = []   # pixel-coord actions (official v1 history)
        self._cur_size = (0, 0)
        self.info.update({"task_id": self.task_id, "n_gold_steps": len(self.steps)})

    # ------------------------------------------------------------------------------------------
    def _reset(self) -> Observation:
        segs = [self.text_seg(self.instruction, kind=Kind.TASK)]
        segs += self._present()
        return Observation(segments=segs)

    def _present(self) -> list:
        """Emit the current gold screenshot; missing images are AUTO_PASS-credited like the official code."""
        while self.cursor < len(self.steps):
            st = self.steps[self.cursor]
            p = self.image_root / st.get("image_name", "")
            # 0-byte files ship inside the official imgs.zip (2 screenshots); the official evaluator
            # cannot open them either and AUTO_PASSes the step, so treat them as missing
            if st.get("image_name") and p.exists() and p.stat().st_size > 0:
                with Image.open(p) as im:
                    self._cur_size = im.size
                segs = [self.image_seg(p, gold_step=st["step_index"], gold_pos=self.cursor)]
                if self.include_xml and st.get("image_xml"):
                    xp = self.xml_root / st["image_xml"]
                    if xp.exists():
                        segs.append(self.text_seg(xp.read_text(errors="ignore"), gold_step=st["step_index"],
                                                  gold_pos=self.cursor))
                return segs
            self.records.append({
                "task_id": self.task_id, "step_index": st["step_index"],
                "prediction": {"action": {**ERROR_ACTION, "action": "AUTO_PASS"}},
                "execution_status": "error", "execution_message": f"image missing: {st.get('image_name')}",
                "image_missing": True, "credited_as_correct": True, "image_name": st.get("image_name"),
            })
            self.cursor += 1
        self.finish(self.records, terminated_by="env_done")
        return []

    @property
    def current_gold(self) -> dict | None:
        return self.steps[self.cursor] if self.cursor < len(self.steps) else None

    def tools(self) -> list[ToolSpec]:
        return [ToolSpec("act", "Perform exactly one GUI action on the current screen. Coordinates are 0-1000 "
                                "relative ((0,0)=top-left).", ACT_SCHEMA, self._t_act)]

    # ------------------------------------------------------------------------------------------
    def record_action(self, action: dict, error: str | None = None) -> None:
        """Convert to pixel coords (official denormalization) and store the prediction for the current gold step."""
        st = self.current_gold
        if st is None:
            return
        action = dict(action)
        for fx, fy in (("x", "y"), ("x_end", "y_end")):  # unpack x=[x, y] style pairs
            v = action.get(fx)
            if isinstance(v, (list, tuple)) and len(v) == 2:
                action[fx] = v[0]
                if action.get(fy) in (None, ""):
                    action[fy] = v[1]
            w2 = action.get(fy)
            if isinstance(w2, (list, tuple)) and len(w2) == 2:
                action[fy] = w2[1]
        act = {**ERROR_ACTION, **{k: v for k, v in action.items() if k in ERROR_ACTION}}
        w, h = self._cur_size
        pix = copy.deepcopy(act)
        for fx, fy in (("x", "y"), ("x_end", "y_end")):
            try:
                pix[fx], pix[fy] = self.mapper.to_pixel(float(act.get(fx) or 0), float(act.get(fy) or 0), w, h)
            except (TypeError, ValueError):
                pix[fx], pix[fy] = 0, 0
        pred = {"action": pix}
        rec = {"task_id": self.task_id, "step_index": st["step_index"], "prediction": pred,
               "execution_status": "error" if (error or act["action"] == "ERROR") else "success",
               "execution_message": error or "model inference completed", "raw_action": act}
        self.records.append(rec)
        if act["action"] != "AUTO_PASS":
            self.pixel_history.append(copy.deepcopy(pix))

    def gold_act_args(self, step: dict | None = None) -> dict:
        """The gold action of the current step as `act` arguments in the model's coordinate system
        (inverse of the scorer's denormalization). Used by teacher forcing."""
        st = step if step is not None else self.current_gold
        form = dict((st or {}).get("actionForm") or {})
        out: dict = {"action": str(form.get("action") or "wait")}
        w, h = self._cur_size
        bbox = form.get("bbox") or []
        for fx, fy in (("x", "y"), ("x_end", "y_end")):
            px, py = form.get(fx), form.get(fy)
            if (px in (None, "") or py in (None, "")) and fx == "x" and len(bbox) == 4:
                px, py = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
            try:
                px, py = float(px), float(py)
            except (TypeError, ValueError):
                continue
            if w and h:
                mx, my = self.mapper.from_pixel(px, py, w, h)
                out[fx], out[fy] = int(round(mx)), int(round(my))
        for k in ("value", "direction", "distance"):
            v = form.get(k)
            if isinstance(v, str) and v:
                out[k] = v
        return out

    SKIP_TEXT = "No valid action was given for that screen; it is recorded as an error and the task goes on."

    def skip_step(self, reason: str) -> Observation:
        """The current step gets an ERROR action (official protocol for a failed inference) and the next screen
        is shown; used by the backend after repeated format errors."""
        obs = self._t_act({"action": "ERROR", "_error": reason})
        return Observation(segments=[self.text_seg(self.SKIP_TEXT, tool_result=True)] + list(obs.segments))

    def partial_prediction(self):
        return self.records

    def _t_act(self, args) -> Observation:
        gold = self.current_gold
        if self.probe_teacher:
            pred, self.probe_prediction = self.probe_prediction, None
            if pred is None:  # should not happen: the proxy sets it before every forced act
                pred = {"action": "ERROR", "_error": "probe: no model prediction recorded"}
            self.record_action(pred, error=pred.get("_error"))
        else:
            self.record_action(args, error=args.get("_error"))
        self.cursor += 1
        lines = [f"Action recorded for step {gold['step_index'] if gold else '?'}."]
        if self.history_source == "gold" and gold is not None:
            lines.append("Reference action executed: " + json.dumps(gold.get("actionForm", {}), ensure_ascii=False))
        segs = [self.text_seg(" ".join(lines), tool_result=True)]
        if self.cursor >= len(self.steps):
            self.finish(self.records, terminated_by="env_done")
            segs.append(self.text_seg("The trajectory has ended.", tool_result=True))
        else:
            segs += self._present()
        return Observation(segments=segs)
