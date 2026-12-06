"""PromptLedger: count + classify the request that was ACTUALLY sent to vLLM (docs/agent-runtime-architecture.md §6.2, §6.3).

Counting and classification are separate:
  * every part of the request is counted directly (tokenizer / processor on the real pixels),
    independent of whether it can be matched;
  * matching only assigns a category; failures land in unmatched_image / unmatched_text;
  * template_overhead = rendered-template total minus the sum of counted parts. It is NOT
    "vLLM prompt_tokens minus known", so misclassified tokens cannot hide in it.
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable

from vagent.core.types import Category as C, Kind
from vagent.core.vision import load_image_from_url, perceptual_hash, pixel_hash, url_path
from vagent.profiling.counters import TokenCounter, openai_text
from vagent.profiling.registry import ImageEntry, SegmentRegistry, TextEntry

MIN_SUBSTRING_LEN = 8  # shorter registered texts must match a whole part exactly


@dataclass
class LedgerResult:
    seg_tokens: dict[str, int]
    total: int
    n_images: int
    n_messages: int
    unmatched_image_n: int
    resized_image_n: int
    unmatched_text_tokens: int
    harness_injected_tokens: int
    matched_ids: list[str]
    image_details: list[dict]
    flags: list[str] = field(default_factory=list)
    ledger_error: float | None = None
    expected_missing: list[str] = field(default_factory=list)
    expected_extra: list[str] = field(default_factory=list)
    # per matched segment: tokens actually counted for it in this request + its category (memory log)
    seg_detail: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def overhead(self) -> int:
        return self.seg_tokens.get(C.TEMPLATE_OVERHEAD, 0)

    def to_row(self) -> dict[str, Any]:
        row = {f"seg_tokens.{k}": self.seg_tokens.get(k, 0) for k in C.ALL}
        row.update({
            "ledger_total": self.total, "ledger_error": self.ledger_error, "n_images": self.n_images,
            "n_messages": self.n_messages, "unmatched_image_n": self.unmatched_image_n,
            "resized_image_n": self.resized_image_n, "unmatched_text_tokens": self.unmatched_text_tokens,
            "harness_injected_tokens": self.harness_injected_tokens, "flags": ",".join(self.flags),
            "expected_missing_n": len(self.expected_missing), "expected_extra_n": len(self.expected_extra),
        })
        return row


class PromptLedger:
    def __init__(self, counter: TokenCounter, phash_max_distance: int = 6, error_threshold: float = 0.01):
        self.counter = counter
        self.phash_max_distance = phash_max_distance
        self.error_threshold = error_threshold

    # ------------------------------------------------------------------------------------------
    def account(self, request: dict, registry: SegmentRegistry | None,
                injected_texts: Iterable[str] = (), expected_ids: set[str] | None = None,
                prompt_tokens: int | None = None) -> LedgerResult:
        messages: list[dict] = request.get("messages", [])
        tools = request.get("tools") or None
        images, texts, current_step = registry.snapshot() if registry else ([], [], -1)
        cnt = self.counter
        tok: dict[str, int] = defaultdict(int)
        matched_ids: list[str] = []
        image_tokens: list[int] = []
        image_details: list[dict] = []
        unmatched_img = resized = 0
        seg_detail: dict[str, dict[str, Any]] = {}

        def _credit(seg_id: str, n: int, cat: str) -> None:
            d = seg_detail.setdefault(seg_id, {"tokens": 0, "category": cat})
            d["tokens"] += int(n)

        tok[C.TOOL_SCHEMA] += cnt.tools_tokens(tools)

        img_matcher = _ImageMatcher(images, self.phash_max_distance)
        txt_matcher = _TextMatcher(texts)
        injected = sorted({t for t in injected_texts if t}, key=len, reverse=True)
        unmatched_text_tokens = injected_tokens = 0

        for m in messages:
            role = m.get("role")
            content = m.get("content")
            if role == "assistant":
                t = openai_text(content)
                if t:
                    tok[C.HIST_ACTION] += cnt.text(t)
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    tok[C.HIST_ACTION] += cnt.text(json.dumps({"name": fn.get("name"), "arguments": fn.get("arguments")}))
                if m.get("reasoning_content") and cnt.includes_history_reasoning:
                    tok[C.HIST_REASONING] += cnt.text(m["reasoning_content"])
                continue
            parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
            for p in parts:
                ptype = p.get("type")
                if ptype in ("image_url", "image"):
                    url = p["image_url"]["url"] if ptype == "image_url" else p.get("image", "")
                    img = load_image_from_url(url)
                    img.load()
                    n = cnt.image(img)
                    image_tokens.append(n)
                    entry, how = img_matcher.match(url, img)
                    det = {"url_kind": url.split(":", 1)[0], "tokens": n, "size": list(img.size), "how": how}
                    if entry is None:
                        unmatched_img += 1
                        tok[C.UNMATCHED_IMAGE] += n
                    else:
                        matched_ids.append(entry.seg.id)
                        det.update({"matched_id": entry.seg.id, "reg_size": list(entry.size)})
                        if tuple(img.size) != tuple(entry.size):
                            resized += 1
                            det["resized"] = True
                        cat = _image_category(entry, current_step)
                        tok[cat] += n
                        _credit(entry.seg.id, n, cat)
                    image_details.append(det)
                elif ptype == "text":
                    text = p.get("text", "")
                    if not text:
                        continue
                    residual, hits = txt_matcher.match(text)
                    for seg, n_occ in hits:
                        matched_ids.append(seg.id)
                        cat = _text_category(seg, current_step)
                        n_tok = cnt.text(seg.text) * n_occ
                        tok[cat] += n_tok
                        _credit(seg.id, n_tok, cat)
                    for inj in injected:
                        if inj in residual:
                            k = residual.count(inj)
                            injected_tokens += cnt.text(inj) * k
                            residual = residual.replace(inj, "\x01")
                    residual = residual.replace("\x01", " ").strip()
                    if residual:
                        n = cnt.text(residual)
                        if role == "system":
                            tok[C.SYSTEM_PROMPT] += n
                        else:
                            unmatched_text_tokens += n
        tok[C.HARNESS_INJECTED] += injected_tokens
        tok[C.UNMATCHED_TEXT] += unmatched_text_tokens

        total = cnt.prompt_total(messages, tools, image_tokens)
        tok[C.TEMPLATE_OVERHEAD] = total - sum(v for k, v in tok.items() if k != C.TEMPLATE_OVERHEAD)

        res = LedgerResult(
            seg_tokens={k: int(tok.get(k, 0)) for k in C.ALL}, total=int(total), n_images=len(image_tokens),
            n_messages=len(messages), unmatched_image_n=unmatched_img, resized_image_n=resized,
            unmatched_text_tokens=unmatched_text_tokens, harness_injected_tokens=injected_tokens,
            matched_ids=matched_ids, image_details=image_details, seg_detail=seg_detail,
        )
        self.check(res, expected_ids, prompt_tokens)
        return res

    # ------------------------------------------------------------------------------------------
    def check(self, res: LedgerResult, expected_ids: set[str] | None, prompt_tokens: int | None) -> None:
        """Per-call automatic checks (docs/agent-runtime-architecture.md §6.3 table)."""
        if res.unmatched_image_n:
            res.flags.append("unmatched_image")
        if res.resized_image_n:
            res.flags.append("resized_image")
        if res.unmatched_text_tokens:
            res.flags.append("unmatched_text")
        if res.overhead < 0:
            res.flags.append("negative_overhead")
        if prompt_tokens:
            res.ledger_error = abs(res.total - prompt_tokens) / max(prompt_tokens, 1)
            if res.ledger_error > self.error_threshold:
                res.flags.append("ledger_error")
        if expected_ids is not None:
            got = set(res.matched_ids)
            res.expected_missing = sorted(expected_ids - got)
            res.expected_extra = sorted(got - expected_ids)
            if res.expected_missing or res.expected_extra:
                res.flags.append("expected_mismatch")


# ----------------------------------------------------------------------------------------------
def _image_category(entry: ImageEntry, current_step: int) -> str:
    seg = entry.seg
    if seg.kind == Kind.MEMORY:
        return C.MEMORY_INJECTED
    if seg.kind == Kind.TASK:
        return C.TASK_INSTRUCTION
    return C.OBS_CURRENT_IMAGE if seg.step == current_step else C.HIST_IMAGE


def _text_category(seg, current_step: int) -> str:
    if seg.kind == Kind.TASK:
        return C.TASK_INSTRUCTION
    if seg.kind == Kind.MEMORY:
        return C.MEMORY_INJECTED
    if seg.step == current_step:
        return C.OBS_CURRENT_TEXT
    return C.HIST_TOOL_RESULT if seg.meta.get("tool_result") else C.HIST_TEXT_OBS


class _ImageMatcher:
    """URL/path ID -> decoded-pixel hash -> perceptual hash; ties broken by order (seq)."""

    def __init__(self, entries: list[ImageEntry], phash_max_distance: int):
        self.entries = sorted(entries, key=lambda e: e.seq)
        self.max_d = phash_max_distance
        self.used: set[int] = set()
        self.last_seq = 0

    def _pick(self, cands: list[ImageEntry]) -> ImageEntry | None:
        if not cands:
            return None
        fresh = [e for e in cands if e.seq not in self.used]
        after = [e for e in fresh if e.seq > self.last_seq]
        pick = (after or fresh or cands)[0]
        self.used.add(pick.seq)
        self.last_seq = pick.seq
        return pick

    def match(self, url: str, img) -> tuple[ImageEntry | None, str]:
        p = url_path(url)
        if p:
            e = self._pick([e for e in self.entries if e.path == p])
            if e:
                return e, "id"
        ph = pixel_hash(img)
        e = self._pick([e for e in self.entries if e.pixel_hash == ph])
        if e:
            return e, "pixel_hash"
        pph = perceptual_hash(img)
        scored = [(e.phash - pph, e) for e in self.entries]
        scored = [(d, e) for d, e in scored if d <= self.max_d]
        if scored:
            best = min(d for d, _ in scored)
            e = self._pick([e for d, e in scored if d == best])
            return e, f"phash(d={best})"
        return None, "none"


class _TextMatcher:
    """Exact / substring matching of registered texts; repeated identical texts map to segments in order."""

    def __init__(self, entries: list[TextEntry]):
        groups: dict[str, list] = defaultdict(list)
        for e in sorted(entries, key=lambda e: e.seq):
            groups[e.seg.text].append(e.seg)
        self.groups = groups
        self.order = sorted(groups, key=len, reverse=True)
        self.ptr: dict[str, int] = defaultdict(int)

    def _take(self, t: str):
        segs = self.groups[t]
        i = min(self.ptr[t], len(segs) - 1)
        self.ptr[t] += 1
        return segs[i]

    def match(self, text: str) -> tuple[str, list[tuple[Any, int]]]:
        hits: list[tuple[Any, int]] = []
        if text in self.groups:  # whole-part exact match (covers short texts)
            return "", [(self._take(text), 1)]
        rem = text
        for t in self.order:
            if len(t) < MIN_SUBSTRING_LEN or t not in rem:
                continue
            k = rem.count(t)
            for _ in range(k):
                hits.append((self._take(t), 1))
            rem = rem.replace(t, "\x01")
        return rem, hits
