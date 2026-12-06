"""Env base class (docs/agent-runtime-architecture.md §5.1). Every segment an env emits is registered for the ledger."""
from __future__ import annotations

import dataclasses
import re
import shutil
from pathlib import Path

import jsonschema
from PIL import Image

from vagent.core.types import Kind, Observation, Segment, StepRecord, ToolCall, ToolSpec
from vagent.profiling.registry import SegmentRegistry


RECORD_ARG = "progress"
RECORD_DESC = ("Required. Your running task record, rewritten in full at every call (one or two lines): which parts "
               "of the task are already done, with the key facts you found and where (names, numbers, pages), and "
               "what still remains. Write 'all done' once nothing remains.")


_NUM = re.compile(r"-?\d+(\.\d+)?")


def coerce_numeric_strings(args: dict, schema: dict) -> tuple[dict, int]:
    """Text tool mode (2026-11-11): <parameter=x>938</parameter> reaches the env as the string "938", which a
    number-typed property rejected, so Gemma 3 never executed a tap. A bare decimal string is converted where the
    property admits a number; anything else ("[[437, 160]]", '"0.5"') is left for the schema to reject."""
    props = schema.get("properties", {})
    out, n = dict(args), 0
    for k, v in args.items():
        sub = props.get(k) or {}
        types = [sub.get("type")] + [a.get("type") for a in sub.get("anyOf", [])]
        if isinstance(v, str) and _NUM.fullmatch(v.strip()) and ("number" in types or "integer" in types):
            f = float(v)
            out[k] = int(f) if f.is_integer() and "." not in v else f
            n += 1
    return out, n


def with_progress_record(spec: ToolSpec, log: list) -> ToolSpec:
    """Run option `progress_record` (2026-10-24): the tool gets a required `progress` argument, the agent's own running
    record of what is done and what remains. It stays in the agent's tool-call history (actions are never
    rewritten by a memory policy); the argument is removed before the tool runs, so actions and scoring are
    unchanged, and every record is kept in env.info["progress_record"]."""
    schema = dict(spec.params_schema)
    schema["properties"] = {**schema.get("properties", {}), RECORD_ARG: {"type": "string", "description": RECORD_DESC}}
    if not spec.terminal:   # optional on finish: a forced final answer must not fail on a missing record
        schema["required"] = list(schema.get("required", [])) + [RECORD_ARG]

    def fn(args, _fn=spec.fn):
        args = dict(args)
        log.append(args.pop(RECORD_ARG, ""))
        return _fn(args)
    return dataclasses.replace(spec, params_schema=schema, fn=fn)


class Env:
    """Subclasses implement `_reset() -> Observation` and `tools()`.

    Step counter: reset() is step 0; every executed tool call increments it. The registry's
    current_step follows it, which is how the ledger tells "current" from "history".
    """

    system_prompt: str = ""

    def __init__(self, episode_id: str, registry: SegmentRegistry, media_dir: str | Path):
        self.episode_id = episode_id
        self.registry = registry
        self.media_dir = Path(media_dir)
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.step_idx = 0
        self.done = False
        self.terminated_by = ""
        self.prediction = None
        self.log: list[StepRecord] = []
        self.info: dict = {}
        self._n_seg = 0
        self._tools: dict[str, ToolSpec] | None = None
        # tools contributed by the context policy (e.g. hist_images `recall`); dispatched like env tools
        self.extra_tools: list[ToolSpec] = []
        self.progress_record = False   # run option `progress_record`: every tool takes the agent's running `progress` record

    # ---- to implement ------------------------------------------------------------------------
    def _reset(self) -> Observation:
        raise NotImplementedError

    def tools(self) -> list[ToolSpec]:
        raise NotImplementedError

    # ---- public API --------------------------------------------------------------------------
    def all_tools(self) -> list[ToolSpec]:
        """Env tools + policy-contributed tools (what the agent is offered)."""
        own = self.tools()
        names = {t.name for t in own}
        clash = [t.name for t in self.extra_tools if t.name in names]
        if clash:
            raise ValueError(f"policy tools clash with env tools: {clash}")
        tools = own + list(self.extra_tools)
        if self.progress_record:
            log = self.info.setdefault("progress_record", [])
            tools = [with_progress_record(t, log) for t in tools]
        return tools

    def reset(self) -> Observation:
        self.step_idx = 0
        self.registry.set_step(0)
        return self._reset()

    def execute(self, call: ToolCall) -> Observation:
        """Validate args, advance the step counter, run the tool, log it."""
        if self._tools is None:
            self._tools = {t.name: t for t in self.all_tools()}
        spec = self._tools.get(call.name)
        if spec is None:
            return self.error_obs(f"Unknown tool '{call.name}'. Available: {sorted(self._tools)}")
        args, n = coerce_numeric_strings(call.args, spec.params_schema)
        if n:
            call = dataclasses.replace(call, args=args)
            self.info["n_coerced_args"] = self.info.get("n_coerced_args", 0) + n
        try:
            jsonschema.validate(call.args, spec.params_schema)
        except jsonschema.ValidationError as e:
            self.info["n_invalid_args"] = self.info.get("n_invalid_args", 0) + 1
            return self.error_obs(f"Invalid arguments for {call.name}: {e.message}")
        self.step_idx += 1
        self.registry.set_step(self.step_idx)
        obs = spec.fn(call.args)
        self.log.append(StepRecord(step=self.step_idx, tool=call.name, args=call.args, obs_text=obs.text[:2000],
                                   n_images=len(obs.images), is_error=obs.is_error))
        return obs

    def close(self) -> None:
        pass

    # ---- helpers for subclasses --------------------------------------------------------------
    def _sid(self, tag: str) -> str:
        self._n_seg += 1
        return f"{self.episode_id}/s{self.step_idx:03d}/{self._n_seg:04d}_{tag}"

    def text_seg(self, text: str, kind: str = Kind.OBS_TEXT, tool_result: bool = False, **meta) -> Segment:
        seg = Segment(id=self._sid("t"), kind=kind, step=self.step_idx, text=text,
                      meta={"tool_result": tool_result, **meta})
        return self.registry.register(seg)

    def image_seg(self, path: str | Path, kind: str = Kind.OBS_IMAGE, copy: bool = False, **meta) -> Segment:
        """Register an image. copy=True puts a per-episode copy in media/ (unique file path = ID)."""
        path = Path(path)
        sid = self._sid("i")
        if copy:
            dst = self.media_dir / (sid.split("/", 1)[1].replace("/", "_") + path.suffix)
            shutil.copyfile(path, dst)
            path = dst
        seg = Segment(id=sid, kind=kind, step=self.step_idx, image_path=str(path.resolve()), meta=dict(meta))
        return self.registry.register(seg)

    def save_image(self, img: Image.Image, tag: str) -> Path:
        p = self.media_dir / f"s{self.step_idx:03d}_{self._n_seg + 1:04d}_{tag}.png"
        img.convert("RGB").save(p)
        return p

    def error_obs(self, msg: str) -> Observation:
        # errors are not registered as env segments of a step (they may occur without advancing);
        # registering keeps them classifiable instead of "unmatched".
        seg = Segment(id=self._sid("err"), kind=Kind.OBS_TEXT, step=self.step_idx, text=msg,
                      meta={"tool_result": True, "error": True})
        self.registry.register(seg)
        return Observation(segments=[seg], is_error=True)

    def finish(self, prediction, terminated_by: str = "finish") -> None:
        self.prediction = prediction
        self.done = True
        self.terminated_by = terminated_by
