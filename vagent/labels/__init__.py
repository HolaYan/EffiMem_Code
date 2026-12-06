"""v8 (2026-10-26): signed-loss labels for the learned allocation predictor (paper-draft sec/3_method.tex).

A label is the token-normalized change of the reference output's NLL when ONE history slot (an earlier image in
the prompt) is shown in another representation (its verbatim text, its short text, or a placeholder), measured
on the recorded reference trajectory (full history) at the call where the slot is history, and at later calls
("future consumers") as the same replacement persists. The forwards are plain vLLM chat completions with
prompt_logprobs (no generation), so the labels are exact under the reader's own template and preprocessing.

    reference.py  reads a recorded run (requests/*.json) and renders the alternatives of every slot
    nll.py        the scoring request / response parsing (Qwen chat template)
    generate.py   the CLI: samples calls and slots, runs the forwards, writes labels.jsonl (+ parquet)
"""
