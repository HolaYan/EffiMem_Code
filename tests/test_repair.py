"""Tool-call syntax repair (vagent/core/repair.py, 2026-10-31)."""
import json

from vagent.core.repair import declared_params, repair_response, repair_text_call

SYS = {"role": "system", "content": "You have access to the following functions:\n\n---- BEGIN FUNCTION #1: act ----\n"
       "Description: x\nParameters:\n  (1) action (string, required): a\n  (2) x (number, optional): b\n"
       "  (4) value (string, optional): c\n---- END FUNCTION #1 ----\n---- BEGIN FUNCTION #2: view_pages ----\n"
       "Parameters:\n  (1) pages (array[integer], required): p\n  (2) doc_id (string, optional): d\n---- END FUNCTION #2 ----"}
REQ = {"messages": [SYS, {"role": "user", "content": "go"}]}


def _resp(content=None, tool_calls=None):
    return {"choices": [{"message": {"role": "assistant", "content": content, "tool_calls": tool_calls}}]}


def test_declared_params():
    assert declared_params(REQ) == {"act": ["action", "x", "value"], "view_pages": ["pages", "doc_id"]}


def test_glm_leaked_markup():
    args = {"action": "open_app</arg_key>\n<arg_key>value</arg_key>\n<arg_value>\u6ef4\u6ef4\u51fa\u884c"}
    r, n = repair_response(_resp(tool_calls=[{"id": "1", "type": "function",
                                              "function": {"name": "act", "arguments": json.dumps(args)}}]), REQ)
    assert n == 1 and json.loads(r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == \
        {"action": "open_app", "value": "\u6ef4\u6ef4\u51fa\u884c"}


def test_gemma_bare_tags():
    t = "I open it.\n\n<function=act>\n<action>open_app</action>\n<value>Bilibili</value>\n"
    out, n = repair_text_call(t, declared_params(REQ))
    assert n == 1 and "<parameter=action>open_app</parameter>" in out and "<parameter=value>Bilibili</parameter>" in out
    assert out.rstrip().endswith("</function>")


def test_kimi_parameter_without_equals():
    t = "<function=view_pages>\n<parameter>pages\n[\n 1\n]\n<parameter>doc_id\n4031820.pdf\n</parameter>\n"
    out, n = repair_text_call(t, declared_params(REQ))
    assert n == 1
    assert "<parameter=pages>[\n 1\n]\n</parameter>" in out and "<parameter=doc_id>4031820.pdf\n</parameter>" in out
    assert out.rstrip().endswith("</function>")
    t2 = "<function=finish>\n<parameter>answer>Yes</parameter>\n</function>"
    assert repair_text_call(t2, {})[0] == "<function=finish>\n<parameter=answer>Yes</parameter>\n</function>"


def test_valid_calls_untouched():
    ok = "<function=act>\n<parameter=action>tap</parameter>\n<parameter=x>5</parameter>\n</function>"
    assert repair_text_call(ok, declared_params(REQ)) == (ok, 0)
    resp = _resp(tool_calls=[{"id": "1", "type": "function", "function": {"name": "act", "arguments": '{"action": "tap"}'}}])
    assert repair_response(resp, REQ) == (resp, 0)
    assert repair_response(_resp(content="just text"), REQ)[1] == 0
