"""EgressProxy._prepare (vagent/core/llm.py): agent requests get the run's sampling params and lose harness fields;
rehearsal scoring requests (usage_id rehearse, 2026-10-29) keep prompt_logprobs / add_generation_prompt /
return_token_ids and their own max_tokens and temperature (seed still enforced)."""
from vagent.core.llm import EgressProxy


def _proxy():
    return EgressProxy(["http://127.0.0.1:1"], "served", recorder=None, ledger=None,
                       sampling={"temperature": 0.0, "top_p": 1.0, "max_tokens": 1024, "seed": 0})


def test_agent_request_is_normalised():
    body = {"model": "x", "messages": [], "tools": [], "max_tokens": 5, "temperature": 0.7, "prompt_logprobs": 0,
            "add_generation_prompt": False, "stream": True, "foo": 1}
    req = _proxy()._prepare(body)
    assert req["model"] == "served" and req["stream"] is False
    assert req["max_tokens"] == 1024 and req["temperature"] == 0.0 and req["seed"] == 0
    assert "prompt_logprobs" not in req and "add_generation_prompt" not in req and "foo" not in req


def test_rehearse_request_keeps_scoring_fields():
    body = {"model": "x", "messages": [], "tools": [], "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 0,
            "add_generation_prompt": False, "return_token_ids": True, "stream": True}
    req = _proxy()._prepare(body, "rehearse")
    assert req["prompt_logprobs"] == 0 and req["add_generation_prompt"] is False and req["return_token_ids"] is True
    assert req["max_tokens"] == 1 and req["temperature"] == 0.0 and req["seed"] == 0 and req["stream"] is False
    assert "top_p" not in req


def test_merge_adjacent_roles_for_strict_templates():
    px = EgressProxy(["http://127.0.0.1:1"], "served", recorder=None, ledger=None, sampling={}, merge_adjacent_roles=True)
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "task"}, {"type": "image_url", "image_url": {"url": "file:///a.png"}}]},
            {"role": "assistant", "content": "<function=act>..</function>"},
            {"role": "user", "content": [{"type": "text", "text": "EXECUTION RESULT"}]},
            {"role": "user", "content": "Parameter 'summary' is not allowed"},
            {"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}]
    out = px._prepare({"messages": msgs})["messages"]
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user", "assistant"]
    assert out[3]["content"] == [{"type": "text", "text": "EXECUTION RESULT"}, {"type": "text", "text": "Parameter 'summary' is not allowed"}]
    assert out[4]["content"] == "a\nb"
    assert out[1]["content"][1]["type"] == "image_url"                      # untouched parts keep their shape
    assert px._prepare({"messages": msgs}, "rehearse")["messages"] == msgs  # only agent requests are merged
    assert EgressProxy(["http://127.0.0.1:1"], "served", None, None, sampling={})._prepare({"messages": msgs})["messages"] == msgs
