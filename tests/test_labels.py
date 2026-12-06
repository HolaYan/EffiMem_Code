"""v8 (2026-10-26): signed-loss label generation on a recorded reference run (mock reader + fake scoring server)."""
from __future__ import annotations

import json
import threading
import time

import pandas as pd
import pytest
import uvicorn
from fastapi import FastAPI, Request

from tests.conftest import base_cfg, free_port
from tests.test_xml_text import TEXT_SCREEN
from vagent.labels import generate
from vagent.labels.nll import CharTokenizer, NLLScorer, assistant_turn, clean_reply
from vagent.labels.reference import ReferenceRun, image_groups, render_assignment, replace_slot
from vagent.memory.bank import Bank
from vagent.runner import run


def _fake_scoring_app():
    """Returns prompt logprobs: -0.1 per reply token, worse when a history image became a placeholder (-0.5) or
    text (-0.2). prompt_token_ids end with the char-tokenized assistant turn, so the tail check passes."""
    tok = CharTokenizer()
    app = FastAPI()
    app.state.bodies = []

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        body = await req.json()
        app.state.bodies.append(body)
        msgs = body["messages"]
        assert body["add_generation_prompt"] is False and body["prompt_logprobs"] == 0
        reply = msgs[-1]
        texts = [p.get("text", "") for m in msgs[:-1] if isinstance(m.get("content"), list) for p in m["content"]
                 if p.get("type") == "text"]
        n_notes = sum("on-screen text" in t for t in texts)
        n_ph = sum("omitted from history" in t for t in texts)
        per = -0.1 - 0.05 * n_notes - 0.3 * n_ph   # a note helps a little, a placeholder hurts
        ids = tok("<|im_start|>assistant\n" + assistant_turn(reply))["input_ids"][len("<|im_start|>assistant\n"):]
        n_prefix = 50
        pids = [1] * n_prefix + ids
        plp = [None] + [{str(t): {"logprob": -0.01, "rank": 1, "decoded_token": "x"}} for t in pids[1:n_prefix]] + \
              [{str(t): {"logprob": per, "rank": 1, "decoded_token": chr(t)}} for t in ids]
        return {"id": "fake", "object": "chat.completion", "created": int(time.time()), "model": body["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": len(pids), "completion_tokens": 1, "total_tokens": len(pids) + 1,
                          "prompt_tokens_details": {"cached_tokens": 0}},
                "prompt_logprobs": plp, "prompt_token_ids": pids}

    @app.post("/reset_prefix_cache")
    async def reset():
        return {"ok": True}
    return app


class _Srv:
    def __init__(self, app, port):
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.url = f"http://127.0.0.1:{port}"

    def __enter__(self):
        self.thread.start()
        for _ in range(100):
            if self.server.started:
                break
            time.sleep(0.05)
        return self

    def __exit__(self, *a):
        self.server.should_exit = True
        self.thread.join(5)


def test_assistant_turn_matches_qwen_template():
    reply = {"content": None, "tool_calls": [{"id": "c1", "type": "function",
                                              "function": {"name": "act", "arguments": "{\"action\": \"tap\", \"x\": 1, \"y\": 2}"}}]}
    assert assistant_turn(reply) == '<tool_call>\n{"name": "act", "arguments": {"action": "tap", "x": 1, "y": 2}}\n</tool_call><|im_end|>\n'
    reply2 = {"content": "thinking", "tool_calls": reply["tool_calls"]}
    assert assistant_turn(reply2).startswith("thinking\n<tool_call>")
    assert assistant_turn({"content": "The answer is 42."}) == "The answer is 42.<|im_end|>\n"
    c = clean_reply(reply)
    assert c["content"] == "" and c["tool_calls"][0]["function"]["arguments"].startswith("{")


def test_labels_on_recorded_androtmem_run(mock_server, androtmem_data, tmp_path):
    # 1. a recorded reference run (full history) on the mock reader; give every screen an inline UI XML
    gt = androtmem_data["gt_file"]
    tasks = [json.loads(l) for l in open(gt) if l.strip()]
    for t in tasks:
        for s in t["steps"]:
            s["image_xml"] = TEXT_SCREEN
    open(gt, "w").write("\n".join(json.dumps(x) for x in tasks))
    ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    cfg = base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="noop", tool_mode="native")
    run_dir = run(cfg)
    ref = ReferenceRun(run_dir, min_text_chars=40)
    eps = ref.episodes()
    assert len(eps) == 2
    calls = ref.calls(eps[0])
    assert len(calls) >= 4
    last = calls[-1]
    assert last.n_groups == len(image_groups(last.request["messages"]))
    assert len(last.slots) == last.n_groups - 1 and last.slots[0].group == 0 and last.slots[0].step == 0
    s0 = last.slots[0]
    assert s0.text.startswith("[earlier screen (step 0), on-screen text:") and "\u8ba2\u5355\u8be6\u60c5" in s0.text
    assert s0.short.startswith("[earlier screen (step 0), first text:") and len(s0.short) < len(s0.text)
    assert s0.source["has_xml"] and s0.source["image_name"].endswith(".png")
    mod = replace_slot(last.request["messages"], s0, s0.text)
    assert mod[s0.msg_i]["content"][s0.part_i] == {"type": "text", "text": s0.text}
    assert len(image_groups(mod)) == last.n_groups - 1
    assert last.request["messages"][s0.msg_i]["content"][s0.part_i]["type"] == "image_url"   # original untouched
    # the bank: img_text keeps the image and adds the note; thumb_text is a quarter of the image tokens
    bank = Bank({"patch_size": 16, "merge_size": 2}, lambda t: len(t), tmp_path / "thumbs")
    assert [p["type"] for p in bank.render("img_text", s0.url, s0.text)] == ["image_url", "text"]
    th = bank.render("thumb_text", s0.url, s0.text)
    assert th[0]["image_url"]["url"] != s0.url and th[1]["text"] == s0.text
    ci, ct = bank.cost("img", s0.url, None), bank.cost("thumb_text", s0.url, None)
    assert 0 < ct < ci and ct <= ci // 3
    assert bank.legal_moves("img_text", s0.url, s0.text) == ["thumb_text", "text", "placeholder"]
    assert bank.legal_moves("text", s0.url, s0.text) == ["placeholder"] and bank.legal_moves("placeholder", s0.url, s0.text) == []
    assert bank.legal_moves("img_text", s0.url, None) == ["placeholder"] or "thumb_text" in bank.legal_moves("img_text", s0.url, None)
    assert bank.legal_moves("img", s0.url, s0.text) == ["img_text", "thumb_text", "text", "placeholder"] or \
           bank.legal_moves("img", s0.url, s0.text) == ["thumb_text", "text", "placeholder"]   # img_text only if not more expensive
    both = render_assignment(last.request["messages"], last.slots[:2], [bank.render("placeholder", last.slots[0].url, None),
                                                                        bank.render("img_text", last.slots[1].url, last.slots[1].text)])
    assert len(image_groups(both)) == last.n_groups - 1 and both[last.slots[1].msg_i]["content"][-1]["text"] == last.slots[1].text

    # 2. dry run: plan size (Full+T state: every slot img_text -> three moves each)
    est = generate.main(["--run", str(run_dir), "--out", str(tmp_path / "lab"), "--dry-run", "--calls-every", "2",
                         "--max-slots", "2", "--state", "full_text", "--multi", "1"])
    assert est["episodes"] == 2 and est["forwards"] > est["ref_forwards"] > 0 and est["multi_forwards"] >= 1

    # 3. generation against the fake scoring server
    with _Srv(_fake_scoring_app(), free_port()) as srv:
        serve = tmp_path / "serve.yaml"
        serve.write_text(json.dumps({"model": "mock", "served_model_name": "mock", "replica_urls": [srv.url],
                                     "vision": {"patch_size": 16, "merge_size": 2}}))
        stats = generate.main(["--run", str(run_dir), "--out", str(tmp_path / "lab"), "--serve", str(serve),
                               "--tokenizer", "chars", "--calls-every", "2", "--max-slots", "2", "--concurrency", "4",
                               "--state", "full_text", "--multi", "1"])
        assert stats["failed"] == 0 and stats["ok"] == est["forwards"]
        df = pd.read_parquet(tmp_path / "lab" / "labels.parquet")
        assert len(df) == est["forwards"] and df["ok"].all() and df["tail_ok"].all()
        assert (df["state_kind"] == "full_text").all()
        ref_rows = df[df.rep == "ref"].set_index("call_id")
        alt = df[~df.rep.isin(["ref", "ref2", "multi"])].copy()   # ref2 (v11 noise-floor row) has no slot
        ref2 = df[df.rep == "ref2"].set_index("call_id")
        assert len(ref2) == len(ref_rows) and (ref2["nll"] - ref_rows.loc[ref2.index, "nll"]).abs().max() < 1e-6
        alt["d"] = alt.apply(lambda r: (r.nll - ref_rows.loc[r.call_id, "nll"]) / r.n_out, axis=1)
        # img_text -> placeholder loses the note (-0.05) and adds a placeholder (-0.3): +0.25 per token
        assert (alt[alt.rep == "placeholder"]["d"] - 0.25).abs().max() < 1e-6
        assert (alt[alt.rep == "text"]["d"]).abs().max() < 1e-6        # the note stays: no change in the fake
        assert (alt[alt.rep == "thumb_text"]["d"]).abs().max() < 1e-6
        assert (alt["text_tokens"] > 0).all() and (alt["img_tokens"] > 0).all() and (alt["cost_to"] <= alt["cost_from"]).all()
        multi = df[df.rep == "multi"]
        assert len(multi) >= 1 and all(len(json.loads(c) if isinstance(c, str) else c) >= 2 for c in multi["changes"])
        # a mixed-state run on the same server works and keeps the state per slot
        stats_m = generate.main(["--run", str(run_dir), "--out", str(tmp_path / "lab_mixed"), "--serve", str(serve),
                                 "--tokenizer", "chars", "--calls-every", "2", "--max-slots", "3", "--state", "mixed"])
        dm = pd.read_json(tmp_path / "lab_mixed" / "labels.jsonl", lines=True)
        assert stats_m["failed"] == 0 and set(dm["state_kind"]) <= {"full_text", "ref", "deploy"}
        assert all(len(st) == n for st, n in zip(dm["state"], dm["n_slots"]))
        # the scoring request appends the recorded reply as a complete assistant turn
        b = srv.server.config.app.state.bodies[0]
        assert b["messages"][-1]["role"] == "assistant" and b["max_tokens"] == 1
        # 4. resume skips everything
        stats2 = generate.main(["--run", str(run_dir), "--out", str(tmp_path / "lab"), "--serve", str(serve),
                                "--tokenizer", "chars", "--calls-every", "2", "--max-slots", "2", "--state", "full_text", "--multi", "1"])
        assert stats2["ok"] == 0 and stats2["skipped"] == est["forwards"]


def test_labels_compact_pool_sends_embeds(mock_server, androtmem_data, tmp_path):
    """v12: --compact pool renders thumb_text as the pool2 marker; every forward goes out as image_embeds."""
    from vagent.vision.features import embed_messages, get_provider, pooled_grid
    gt = androtmem_data["gt_file"]
    tasks = [json.loads(l) for l in open(gt) if l.strip()]
    for t in tasks:
        for s in t["steps"]:
            s["image_xml"] = TEXT_SCREEN
    open(gt, "w").write("\n".join(json.dumps(x) for x in tasks))
    ds = {"name": "androtmem", "protocol": "agent", **androtmem_data}
    run_dir = run(base_cfg(mock_server.url, ds, tmp_path, backend="openhands", policy="noop", tool_mode="native"))
    ref = ReferenceRun(run_dir, min_text_chars=40)
    last = ref.calls(ref.episodes()[0])[-1]
    s0 = last.slots[0]
    bank = Bank({"patch_size": 16, "merge_size": 2}, lambda t: len(t), tmp_path / "thumbs", compact="pool", pool_scale=2)
    th = bank.render("thumb_text", s0.url, s0.text)
    assert th[0]["type"] == "image_url" and "/pool2_" in th[0]["image_url"]["url"] and th[1]["text"] == s0.text
    from PIL import Image
    with Image.open(s0.url[len("file://"):]) as im:
        g = pooled_grid(im.size[0], im.size[1], 2)
    assert bank.cost("thumb_text", s0.url, None) == g[1] * g[2] // 4 + 2 and bank.marker_info   # k pooled tokens + start / end
    assert bank.legal_moves("img_text", s0.url, s0.text) == ["thumb_text", "text", "placeholder"]
    prov = get_provider("zeros", None, vision=bank.vision, scales=(2,))
    msgs = render_assignment(last.request["messages"], [s0], [th])
    out, n, n_mk = embed_messages(msgs, bank.marker_info, prov)
    flat = [p for m in out if isinstance(m.get("content"), list) for p in m["content"]]
    assert n_mk == 1 and n == len(image_groups(last.request["messages"])) and not any(p["type"] == "image_url" for p in flat)
    assert sum(p["type"] == "image_embeds" for p in flat) == n
    with pytest.raises(ValueError):
        Bank({}, lambda t: len(t), tmp_path / "t2", compact="pool", pool_scale=3)
    # generation: every forward carries embeds (all images), markers only where the state has thumb_text
    with _Srv(_fake_scoring_app(), free_port()) as srv:
        serve = tmp_path / "serve.yaml"
        serve.write_text(json.dumps({"model": "mock", "served_model_name": "mock", "replica_urls": [srv.url],
                                     "vision": {"patch_size": 16, "merge_size": 2}}))
        stats = generate.main(["--run", str(run_dir), "--out", str(tmp_path / "lab_pool"), "--serve", str(serve),
                               "--tokenizer", "chars", "--calls-every", "2", "--max-slots", "2", "--concurrency", "4",
                               "--state", "full_text", "--multi", "0", "--compact", "pool", "--features", "zeros"])
        assert stats["failed"] == 0 and stats["ok"] > 0
        df = pd.read_parquet(tmp_path / "lab_pool" / "labels.parquet")
        # full_text states have no pooled slot: ref / ref2 / text / placeholder go out raw, thumb_text and ref_emb as embeds
        assert (df.loc[df.rep == "thumb_text", "n_pooled_parts"] == 1).all() and (df.loc[df.rep == "thumb_text", "n_embeds_parts"] > 1).all()
        assert (df.loc[df.rep.isin(["ref", "ref2", "text", "placeholder"]), "n_embeds_parts"] == 0).all()
        assert (df.rep == "ref_emb").sum() == (df.rep == "ref").sum() and (df.loc[df.rep == "ref_emb", "n_embeds_parts"] > 0).all()
        assert (df.loc[df.rep == "ref_emb", "n_pooled_parts"] == 0).all()
        meta = json.loads((tmp_path / "lab_pool" / "meta.json").read_text())
        assert meta["compact"] == "pool" and meta["pool_scale"] == 2 and meta["embeds_all"] is False and meta["ref_emb"] is True
        # the trainer pairs the embeds-path rows with ref_emb (the fake server scores both paths alike: d = 0 for thumb_text)
        from vagent.controller.predictor import build_examples
        singles, _multis = build_examples(tmp_path / "lab_pool")
        th = [e for e in singles if e["rep_to"] == "thumb_text"]
        assert th and max(abs(e["y_cur"]) for e in th) < 1e-6 and all(abs(e["emb_offset_med"]) < 1e-6 for e in th)
        # --embeds-all: every forward as features, no ref_emb rows
        stats2 = generate.main(["--run", str(run_dir), "--out", str(tmp_path / "lab_pool_all"), "--serve", str(serve),
                                "--tokenizer", "chars", "--calls-every", "2", "--max-slots", "2", "--concurrency", "4",
                                "--state", "full_text", "--multi", "0", "--compact", "pool", "--features", "zeros", "--embeds-all", "1"])
        d2 = pd.read_json(tmp_path / "lab_pool_all" / "labels.jsonl", lines=True)
        assert stats2["failed"] == 0 and (d2["n_embeds_parts"] > 0).all() and not (d2.rep == "ref_emb").any()


def test_scorer_rejects_cached_reply_tokens():
    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text]}
    sc = NLLScorer("http://127.0.0.1:1", "m", Tok())
    ids = sc.reply_ids({"content": "ok"})
    assert len(ids) == len("ok<|im_end|>\n")
