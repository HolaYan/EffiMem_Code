"""Protocol-alignment policies: reproduce a paper's own prompting so numbers can be compared
(docs/agent-runtime-architecture.md §5.4 / §5.2 "all_pages" reference mode). Not memory methods of ours."""
from __future__ import annotations


from vagent.core.messages import segs_to_parts, seg_to_part
from vagent.core.types import Kind, Segment
from vagent.memory.base import Budget, ContextPolicy, EpisodeState


class AndroTMemOfficialPolicy(ContextPolicy):
    """AndroTMem official protocol, single-turn per step: system prompt + [current screenshot, context].

    v1: context = "Task: ...\\nAction History (last k steps): [...]", the model's own predicted
        actions in pixel coordinates.
    v3: context = "Task: ...\\nMilestone Anchors:\\n- [category] event -> why it matters ...": the
        milestone anchors the model itself emitted at every earlier step (its output carries `action`
        and `milestones`), accumulated and capped at the last `v3_max_milestones` - the released form
        of the paper's Anchored State Memory (ASM). Mirrors base_evaluator.py of the official code:
        milestones come from the parsed prediction of each answered step; AUTO_PASS steps (missing
        image) are never model calls, so they add nothing."""

    name = "androtmem_official"
    injected_texts = ("Task: ",)
    implicit_evict_reason = "last_k_window"  # history = last 3 predicted actions; older screenshots/history are dropped

    def __init__(self, env=None, version: str = "v1", compact: bool = False,
                 history_k: int | None = None, v3_max_milestones: int = 50, full_history: bool = False, **cfg):
        super().__init__(env, **cfg)
        from vagent.eval.third_party import androtmem
        if version not in ("v1", "v3"):
            raise NotImplementedError("v2 (previous-step summary) is not wired up yet; v1 and v3 are")
        if version == "v3" and history_k is not None:
            raise ValueError("history_k truncates the v1 action history; it has no meaning for v3")
        if full_history and (version != "v1" or history_k is not None):
            raise ValueError("full_history is the v1 prompt with ALL actions and ALL history screenshots; "
                             "it cannot be combined with v3 or history_k")
        # review §3.2: "Full under the same protocol" - single-turn v1 prompt, but with every predicted
        # action (not the last 3) and every earlier gold screenshot before the current one
        self.full_history = full_history
        self.ns = androtmem()
        self.v3_max_milestones = v3_max_milestones
        self.milestones: list[dict] = []  # v3: accumulated anchors, official unified format
        self.version, self.compact = version, compact
        # None = official (build_context_v1 takes the last 3 itself); an int k truncates the
        # history handed to it (k=0 = memoryless anchor: same prompt shape, empty history)
        self.history_k = history_k
        if history_k is not None:
            self.implicit_evict_reason = f"last_k{history_k}_window"
        self._expected: set[str] = set()
        self._mem: dict[str, Segment] = {}
        self._n = 0

    def system_prompt(self) -> str:
        return self.ns.prompts.get_sys_prompt(version=self.version, coord_scale=1000, compact=self.compact)

    def on_event(self, ev) -> None:
        super().on_event(ev)
        if self.version == "v3" and ev.type == "assistant":
            # one assistant event per step: the official parser never asks for a retry
            from vagent.eval.third_party import androtmem_parse
            self.milestones.extend(self.ns.utils.extract_milestones(androtmem_parse(ev.content or "", version="v3")))

    def store_state(self):
        return {"milestones": list(self.milestones)} if self.version == "v3" else None

    def build(self, state: EpisodeState, budget: Budget) -> list[dict]:
        env = self.env
        if self.version == "v3":
            ctx = self.ns.utils.build_context_v3(env.instruction, self.milestones,
                                                 max_milestones=self.v3_max_milestones)
        elif self.full_history:  # same format as build_context_v1, without its last-3 cut
            import json as _json
            ctx = (f"Task: {env.instruction}\n"
                   f"Action History (last {len(env.pixel_history)} steps): "
                   f"{_json.dumps(env.pixel_history, ensure_ascii=False)}")
        else:
            hist = env.pixel_history if self.history_k is None else \
                (env.pixel_history[-self.history_k:] if self.history_k else [])
            ctx = self.ns.utils.build_context_v1(env.instruction, hist)
        head = f"Task: {env.instruction}\n"
        assert ctx.startswith(head), "official context format changed"
        hist = ctx[len(head):]
        mem = self._mem.get(hist)
        if mem is None:  # identical history strings reuse one segment (keeps matching unambiguous)
            self._n += 1
            mem = env.registry.register(Segment(id=f"{env.episode_id}/mem{self._n:04d}", kind=Kind.MEMORY,
                                                step=env.step_idx, text=hist))
            self._mem[hist] = mem
        cur = [s for s in env.registry.by_id.values() if s.is_image and s.step == env.step_idx]
        task = [s for s in env.registry.by_id.values() if s.kind == Kind.TASK]
        self._expected = {mem.id} | {s.id for s in cur[-1:]} | {s.id for s in task}
        content = []
        if self.full_history:  # every earlier screenshot, oldest first, before the current one
            past = sorted((s for s in env.registry.by_id.values() if s.is_image and s.step < env.step_idx),
                          key=lambda s: s.step)
            content += [seg_to_part(s, state.image_transport) for s in past]
            self._expected |= {s.id for s in past}
        content += [seg_to_part(cur[-1], state.image_transport)] if cur else []
        content.append({"type": "text", "text": ctx})
        return [{"role": "system", "content": state.system_prompt}, {"role": "user", "content": content}]

    def expected_contents(self) -> set[str] | None:
        return set(self._expected) if self._expected else None


class DocAllPagesPolicy(ContextPolicy):
    """Reference (non-agentic) doc QA: all pages (capped, uniformly sub-sampled) in one prompt."""

    name = "doc_all_pages"
    injected_texts = ()

    def __init__(self, env=None, max_pages: int = 64, **cfg):
        super().__init__(env, **cfg)
        self.max_pages = max_pages
        self._segs: list[Segment] | None = None

    def build(self, state: EpisodeState, budget: Budget) -> list[dict]:
        env = self.env
        if self._segs is None:
            self._segs = []
            for did in env.doc_order:
                d = env.docs[did]
                n = d.n_pages
                idx = list(range(n)) if n <= self.max_pages else \
                    sorted({round(i * (n - 1) / (self.max_pages - 1)) for i in range(self.max_pages)})
                for i in idx:
                    self._segs.append(env.text_seg(f"[{did} page {i + 1}]"))
                    self._segs.append(env.image_seg(d.page_image(i), page=i + 1, doc_id=did))
        task = [e for e in self.events if e.type == "task_obs"]
        parts = segs_to_parts(task[0].obs.segments, state.image_transport) if task else []
        parts += segs_to_parts(self._segs, state.image_transport)
        msgs = [{"role": "system", "content": state.system_prompt}, {"role": "user", "content": parts}]
        for ev in self.events:
            if ev.type == "assistant":
                msgs.append({"role": "assistant", "content": ev.content or ""})
            elif ev.type == "feedback":
                msgs.append({"role": "user", "content": ev.content or ""})
        return msgs

    def expected_contents(self) -> set[str] | None:
        return self.env.registry.all_ids() if self.env is not None else None


def make_policy(name: str, env, cfg: dict | None = None) -> ContextPolicy:
    from vagent.memory.noop import NoOpPolicy
    from vagent.memory.history_images import HistoryImagesPolicy
    from vagent.memory.history_images_v2 import HistoryImagesPolicyV2
    from vagent.memory.history_text import HistoryTextPolicy
    from vagent.memory.history_evidence import HistoryEvidencePolicy
    from vagent.memory.history_text_thumb import HistoryTextThumbPolicy
    from vagent.memory.history_pool import HistoryPoolPolicy
    from vagent.memory.history_thumb_ladder import HistoryThumbLadderPolicy
    from vagent.memory.history_learned import HistoryLearnedPolicy
    from vagent.memory.history_trace import HistoryTracePolicy
    from vagent.memory.history_cadoc import HistoryCadocPolicy
    from vagent.memory.history_selfgc import HistorySelfGCPolicy
    cfg = cfg or {}
    table = {"noop": NoOpPolicy, "androtmem_official": AndroTMemOfficialPolicy, "doc_all_pages": DocAllPagesPolicy,
             "hist_images": HistoryImagesPolicy,
             "hist_images_v2": HistoryImagesPolicyV2,  # 2026-10-11: downscale vs model input size (additive)
             "hist_text": HistoryTextPolicy,  # 2026-10-11: history screens as verbatim XML text (additive)
             "hist_evidence": HistoryEvidencePolicy,  # 2026-10-13: fixed-state evidence representation probe (analysis)
             "hist_text_thumb": HistoryTextThumbPolicy,  # 2026-10-15: in-place text + tiny thumbnail (PVM proxy, G0)
             "hist_pool": HistoryPoolPolicy,  # 2026-10-27 (v9): pooled visual features as history levels, image_embeds
             "hist_thumb_ladder": HistoryThumbLadderPolicy,  # 2026-10-28 (v10): matched-budget thumbnail comparator
             "hist_learned": HistoryLearnedPolicy,  # 2026-10-29 (v11)
             "hist_trace": HistoryTracePolicy,
             "hist_cadoc": HistoryCadocPolicy,
             "hist_selfgc": HistorySelfGCPolicy}  # 2026-10-31: Self-GC reproduction (planner on a forked prefix, rehearsal, commit cut)  # 2026-10-31: CADOC reproduction (Cards for tool results, waiting ledger)  # 2026-10-30: TRACE re-implementation (native token subsets, OmniParser prior)  # 2026-10-29 (v11): learned signed-loss predictor + joint planner / serial controls
    if name not in table:
        raise ValueError(f"unknown policy {name}; available {sorted(table)}")
    return table[name](env=env, **cfg)
