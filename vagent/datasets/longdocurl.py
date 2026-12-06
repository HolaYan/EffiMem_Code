"""LongDocURL (2026-10-18; Deng et al., ACL 2025; HF dengchao/LongDocURL, Apache-2.0). 396 PDFs (mean 85.6 pages),
2,325 QA; 52.9% need evidence from several pages. Data: <root>/LongDocURL_public_with_subtask_category.jsonl +
<root>/documents/<doc_no>.pdf (flattened from pdf_files.tar.gz).

Protocol differences from the paper, on purpose (same as our MMLongBench-Doc setting): the agent gets the WHOLE PDF
and reads it with the doc tools (view pages, text search, crop); the paper's main setting feeds a fixed page
window (`images`, ~30 pages around `start_end_idx`). Scoring: the paper follows MMLongBench-Doc (LLM answer
extraction, then rule-based scoring by answer format), so this adapter reuses that pipeline unchanged with the
formats mapped (String -> Str, Integer -> Int; Float, List, None as is). verified = False until checked against
the official evaluation code.
"""
from __future__ import annotations

import json
from pathlib import Path

from vagent.datasets.base import Sample
from vagent.datasets.mmlongbench_doc import MMLongBenchDocAdapter

FORMATS = {"String": "Str", "Integer": "Int", "Float": "Float", "List": "List", "None": "None"}


def int_format(a) -> str:
    """MMLB's Int scorer does int(gold) and so scores 0 for every prediction on golds like "29%" or "$141936"
    (2026-10-21: 6 of the 200 dev questions); those are scored as Float (the Float scorer strips $ and %), and
    golds with words ("$567 thousand") as Str."""
    try:
        int(a)
        return "Int"
    except (TypeError, ValueError):
        pass
    try:
        from vagent.eval.third_party import mmlb
        float(mmlb().score.get_clean_string(str(a)).replace(",", ""))
        return "Float"
    except (TypeError, ValueError):
        return "Str"


class LongDocURLAdapter(MMLongBenchDocAdapter):
    name = "longdocurl"
    verified = False

    def load_all(self) -> list[Sample]:
        out = []
        for line in open(self.root / self.cfg.get("samples_file", "LongDocURL_public_with_subtask_category.jsonl")):
            r = json.loads(line)
            a = r["answer"]
            fmt = FORMATS.get(str(r.get("answer_format")), "Str")
            if fmt == "Int" and not isinstance(a, list):
                fmt = int_format(a)
            data = {**r,
                    "doc_id": f"{r['doc_no']}.pdf",                       # MMLB layout: <documents_dir>/<doc_id>
                    "answer": repr(a) if isinstance(a, list) else str(a),  # MMLB eval_score reads lists as "[...]"
                    "answer_format": fmt,
                    "evidence_pages": list(r.get("evidence_pages") or [])}
            out.append(Sample(id=str(r["question_id"]), data=data))
        return out

    def cluster_of(self, sample):
        return str(sample.data["doc_no"])
