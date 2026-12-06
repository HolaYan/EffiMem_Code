"""SlideVQA -> PVM training samples (2026-10-20; docs side of the PVM, P2).

Reads the Hugging Face parquet shards (NTT-hil-insight/SlideVQA, data/{train,val,test}-*.parquet) directly; the
page images stay inside the shards (scratch is near its file-count quota). One row = one question with its deck's
pages page_1 .. page_20 (PNG/JPEG bytes), the answer and the evidence pages (1-based).

Prompt layout = experiments/archive/svqa_signal.py (the precheck that showed the frozen reader needs old pages): the
question first, then one user turn per page in order ("[page j]" + image), then "Answer the question."; the target
is the reference answer. A page before the recent window is retired: it becomes a memory of k positions
(k in {0, 8, 16, 32, 64}; 0 = its text record only, "[page j: no longer shown]" when there is none), budgets
non-increasing with age (data_androidcontrol.sample_state). Training uses only the train split; val is for model
selection and test stays held out.

Text records (2026-10-21): `page_texts` gives the retired pages their OCR text (experiments/svqa_ocr.py, distilled
and capped as in svqa_signal.py), so "drop" becomes text only and k=* becomes text + memory. A sample with
"thumb": n shows each k = 0 page as an n-token thumbnail instead (the text + thumbnail baseline at the PVM's budget).

The sample format is the AndroidControl one (t, retired, recent, ks), with t = number of pages, so PVMTrainer and
run_train's evaluation conditions (drop / k=* / full / other) apply unchanged; DeckQA provides the doc prompt
through PVMTrainer's `messages` / `target` hook.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from vagent.pvm.data_androidcontrol import KS, sample_state

SYSTEM = "You read a slide deck one page at a time and then answer a question about it. Answer with a short phrase."
MAX_PAGES = 20


@dataclass
class DeckQA:
    qa_id: int
    deck: str
    question: str
    answer: str
    evidence: list                                # 1-based page numbers
    screenshots: list = field(repr=False)         # image bytes per page (name kept for PVMTrainer)

    # PVMTrainer hook: the doc prompt instead of the GUI one
    def messages(self, sample: dict, texts: dict | None = None, prompt: bool = False) -> tuple[list, list]:
        texts = texts or {}
        ks = dict(zip(sample["retired"], sample["ks"]))
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "text", "text": f"Question: {self.question}"}]}]
        plan = []
        if prompt:
            msgs[1]["content"].append({"type": "image"})
            plan.append(("prompt",))
        for j in range(sample["t"]):
            if j in ks:
                t = texts.get(j)
                thumb = sample.get("thumb") if ks[j] == 0 else None
                head = (f"[page {j + 1}, its text:\n{t}]" if t else
                        f"[page {j + 1}, compressed]" if ks[j] > 0 or thumb else f"[page {j + 1}: no longer shown]")
                content = [{"type": "text", "text": head}]
                if ks[j] > 0:
                    content.append({"type": "image"})
                    plan.append(("mem", j, ks[j]))
                elif thumb:
                    content.append({"type": "image"})
                    plan.append(("thumb", j, thumb))
            else:
                content = [{"type": "text", "text": f"[page {j + 1}]"}, {"type": "image"}]
                plan.append(("real", j))
            msgs.append({"role": "user", "content": content})
        msgs.append({"role": "user", "content": [{"type": "text", "text": "Answer the question."}]})
        return msgs, plan

    def target(self, sample: dict) -> str:
        return self.answer


def page_texts(ocr: dict | None, q: DeckQA, n_pages: int, max_chars: int = 2000) -> dict:
    """{0-based page: distilled OCR text} for the first n_pages pages (ocr = the "pages" of an svqa_ocr.py cache)."""
    from vagent.memory.ocr_text import OcrLine, ocr_distill
    lines = (ocr or {}).get(q.deck) or {}
    out = {}
    for j in range(n_pages):
        t = ocr_distill([OcrLine.from_list(x) for x in lines.get(str(j + 1)) or []], max_chars=max_chars).text
        if t:
            out[j] = t
    return out


def _bytes(v) -> bytes | None:
    """An HF `image` cell: {"bytes": ..., "path": ...} (or raw bytes); None for a missing page."""
    if v is None:
        return None
    if isinstance(v, dict):
        return v.get("bytes")
    return bytes(v)


def iter_rows(shards, columns_only: bool = False):
    """DeckQA per row, shard by shard, in row groups (one 20-page row is ~2.5 MB; whole shards are ~1 GB)."""
    import pyarrow.parquet as pq
    for path in shards:
        f = pq.ParquetFile(str(path))
        pcols = [c for c in f.schema_arrow.names if c.startswith("page_")]
        pcols.sort(key=lambda c: int(c.split("_")[1]))
        cols = ["deck_name", "qa_id", "question", "answer", "evidence_pages"] + ([] if columns_only else pcols)
        for rg in range(f.num_row_groups):
            for r in f.read_row_group(rg, columns=cols).to_pylist():
                pages = [] if columns_only else [_bytes(r[c]) for c in pcols]
                while pages and pages[-1] is None:      # shorter decks: trailing empty pages
                    pages.pop()
                yield DeckQA(int(r["qa_id"]), r["deck_name"], r["question"], str(r["answer"]),
                             [int(x) for x in (r["evidence_pages"] or [])], pages)


def shards(root, split: str) -> list:
    from pathlib import Path
    return sorted(Path(root).glob(f"data/{split}-*.parquet"))


def usable(q: DeckQA, window: int) -> bool:
    """Evidence entirely before the recent window (removing old pages removes the evidence; as the precheck),
    and every page present."""
    n = len(q.screenshots)
    return (n > window and all(p is not None for p in q.screenshots) and bool(q.evidence)
            and max(q.evidence) <= n - window)


def collect(root, split: str, n: int, window: int = 2, seed: int = 0, decks: set | None = None) -> list:
    """Up to n usable questions of a split (reservoir over the split, seeded; `decks` restricts to those decks)."""
    rng, out, seen = random.Random(seed), [], 0
    for q in iter_rows(shards(root, split)):
        if (decks is not None and q.deck not in decks) or not usable(q, window):
            continue
        seen += 1
        if len(out) < n:
            out.append(q)
        else:
            i = rng.randrange(seen)
            if i < n:
                out[i] = q
    return out


def make_samples(q: DeckQA, window: int = 2, per_episode: int = 1, rng: random.Random | None = None, ks=KS) -> list:
    """The decision point is the answer after the last page; one compression state per sample."""
    rng = rng or random.Random(q.qa_id)
    t = len(q.screenshots)
    n_ret = t - window
    return [{"episode_id": q.qa_id, "t": t, "retired": list(range(n_ret)), "recent": list(range(n_ret, t)),
             "ks": sample_state(n_ret, rng, ks), "target": q.answer} for _ in range(per_episode)]

