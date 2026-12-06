"""data_slidevqa: HF parquet rows -> DeckQA, usable filter, samples, and the doc prompt plan."""
import io
import random

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from vagent.pvm import data_slidevqa as sv  # noqa: E402


def _png(c):
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (64, 48), (c, c, c)).save(b, "PNG")
    return b.getvalue()


def _shard(path, rows):
    cols = {"deck_name": [], "deck_url": [], "qa_id": [], "question": [], "answer": [], "arithmetic_expression": [],
            "evidence_pages": []}
    for i in range(1, 21):
        cols[f"page_{i}"] = []
    for r in rows:
        for k in ("deck_name", "qa_id", "question", "answer", "evidence_pages"):
            cols[k].append(r[k])
        cols["deck_url"].append("")
        cols["arithmetic_expression"].append("")
        for i in range(1, 21):
            cols[f"page_{i}"].append({"bytes": _png(i), "path": None} if i <= r["n"] else None)
    pq.write_table(pa.table(cols), path, row_group_size=2)


def test_rows_filter_samples_messages(tmp_path):
    (tmp_path / "data").mkdir()
    _shard(tmp_path / "data" / "train-00000-of-00001.parquet", [
        {"deck_name": "a", "qa_id": 1, "question": "q1?", "answer": "x", "evidence_pages": [3], "n": 20},
        {"deck_name": "a", "qa_id": 2, "question": "q2?", "answer": "y", "evidence_pages": [20], "n": 20},  # in window
        {"deck_name": "b", "qa_id": 3, "question": "q3?", "answer": "z", "evidence_pages": [2, 5], "n": 12},
    ])
    rows = list(sv.iter_rows(sv.shards(tmp_path, "train")))
    assert [len(r.screenshots) for r in rows] == [20, 20, 12]
    got = sv.collect(tmp_path, "train", 10, window=2)
    assert sorted(q.qa_id for q in got) == [1, 3]
    q = [q for q in got if q.qa_id == 3][0]
    s = sv.make_samples(q, window=2, rng=random.Random(0))[0]
    assert s["t"] == 12 and s["retired"] == list(range(10)) and s["recent"] == [10, 11]
    assert s["ks"] == sorted(s["ks"])
    s = {**s, "ks": [0] * 5 + [16] * 5}
    msgs, plan = q.messages(s, texts={0: "hello"})
    assert plan == [("mem", j, 16) for j in range(5, 10)] + [("real", 10), ("real", 11)]
    assert "its text:\nhello" in msgs[2]["content"][0]["text"]
    assert msgs[3]["content"][0]["text"] == "[page 2: no longer shown]"
    assert msgs[-1]["content"][0]["text"] == "Answer the question." and q.target(s) == "z"


def test_text_records_and_thumb_baseline():
    from vagent.pvm.train import _thumb
    q = sv.DeckQA(1, "d", "Q?", "A", [1], [_png(i) for i in range(4)])
    ocr = {"d": {"1": [["Revenue 2019", [0, 0, 100, 20], 0.99]], "3": [["recent page", [0, 0, 100, 20], 0.99]]}}
    texts = sv.page_texts(ocr, q, 4)
    assert set(texts) == {0, 2} and "Revenue 2019" in texts[0]
    s = {"t": 4, "retired": [0, 1], "recent": [2, 3], "ks": [0, 0]}
    msgs, plan = q.messages(s, texts)
    assert ("thumb", 0, 64) not in plan and "Revenue 2019" in msgs[2]["content"][0]["text"]
    assert msgs[3]["content"][0]["text"] == "[page 2: no longer shown]"
    assert not any("recent page" in c.get("text", "") for m in msgs[2:] for c in m["content"])
    msgs, plan = q.messages({**s, "thumb": 64}, texts)
    assert plan[:2] == [("thumb", 0, 64), ("thumb", 1, 64)] and msgs[3]["content"][0]["text"] == "[page 2, compressed]"
    from PIL import Image
    w, h = Image.open(io.BytesIO(_thumb(_png(0), 64))).size
    assert 40 <= (w // 32) * (h // 32) <= 90
