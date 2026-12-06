"""Canary dataset (docs/agent-runtime-architecture.md §6.3): a synthetic 2-step episode whose env-content token counts are
known in advance. Run it on every backend (and on the real server with HFCounter via healthcheck):
env categories must be identical across backends and nothing may be unmatched."""
from __future__ import annotations

from PIL import Image, ImageDraw

from vagent.core.types import Kind, Observation, ToolSpec
from vagent.datasets.base import DatasetAdapter, Sample, ScoreContext
from vagent.envs.base import Env

TASK = "Question: what is shown?"
VIEW_TEXT = "[page 1]"
# ApproxCounter expectations (Qwen3-VL rule). With HFCounter only the image counts are fixed.
EXPECTED_APPROX = {"task_instruction": 6, "hist_image": 198, "obs_current_image": 302, "obs_current_text": 4}


class CanaryEnv(Env):
    system_prompt = "You are a test agent. Call view, then finish."

    def _reset(self) -> Observation:
        a = Image.new("RGB", (448, 448), (200, 30, 30))
        ImageDraw.Draw(a).text((20, 20), "A", fill=(255, 255, 255))
        return Observation([self.text_seg(TASK, kind=Kind.TASK), self.image_seg(self.save_image(a, "a"))])

    def tools(self):
        return [ToolSpec("view", "view page 1", {"type": "object", "properties": {"page": {"type": "integer"}}}, self._view),
                ToolSpec("finish", "submit", {"type": "object", "properties": {"answer": {"type": "string"}},
                                             "required": ["answer"]}, self._finish, terminal=True)]

    def _view(self, args):
        b = Image.new("RGB", (640, 480), (30, 200, 30))
        ImageDraw.Draw(b).text((20, 20), "B", fill=(0, 0, 0))
        return Observation([self.text_seg(VIEW_TEXT, tool_result=True), self.image_seg(self.save_image(b, "b"))])

    def _finish(self, args):
        self.finish(args["answer"])
        return Observation([self.text_seg("Answer submitted.", tool_result=True)])


class CanaryAdapter(DatasetAdapter):
    name = "canary"
    verified = True

    def load_all(self):
        return [Sample(id=f"c{i}") for i in range(self.cfg.get("n", 1))]

    def make_env(self, sample, episode_id, registry, media_dir):
        env = CanaryEnv(episode_id, registry, media_dir)
        env.info.update({"sample_id": sample.id, "dataset": self.name})
        return env

    def max_steps(self, sample, default):
        return 4

    def score(self, episodes, ctx: ScoreContext):
        for ep in episodes:
            ep["score"] = float(ep.get("terminated_by") == "finish")
        return {"finished": sum(ep["score"] for ep in episodes), "n": len(episodes)}
