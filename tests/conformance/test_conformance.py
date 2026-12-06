"""Both backends on the canary (exact env-category counts) and on MMLB-Doc (conformance comparer)."""
from __future__ import annotations

import pandas as pd
import pytest

from tests.conftest import base_cfg
from tests.conformance.compare_runs import compare
from vagent.datasets.canary import EXPECTED_APPROX
from vagent.runner import run


@pytest.mark.parametrize("backend", ["openhands", "minimal"])
def test_canary_on_backend(mock_server, tmp_path, backend):
    cfg = base_cfg(mock_server.url, {"name": "canary"}, tmp_path, backend=backend, name=f"canary_{backend}")
    run_dir = run(cfg)
    calls = pd.read_parquet(run_dir / "calls.parquet")
    second = calls[calls.usage_id == "agent"].sort_values("t_start").iloc[1]
    for cat, n in EXPECTED_APPROX.items():
        assert second[f"seg_tokens.{cat}"] == n, (backend, cat)
    assert second["unmatched_image_n"] == 0 and second["seg_tokens.unmatched_text"] == 0
    assert abs(second["ledger_total"] - second["prompt_tokens"]) == 0


def test_backends_conform_on_mmlb(mock_server, mmlb_data, tmp_path):
    ds = {"name": "mmlongbench_doc", "root": str(mmlb_data), "docs_cache": str(tmp_path / "cache"),
          "extractor": {"mode": "none"}}
    ref = run(base_cfg(mock_server.url, ds, tmp_path, backend="openhands", name="ref"))
    new = run(base_cfg(mock_server.url, ds, tmp_path, backend="minimal", name="new"))
    res = compare(ref, new)
    assert res["pass"], res["problems"]
    # the harnesses differ only in their own overhead, which is reported
    assert res["harness_tokens"]["ref"]["harness_injected"] > 0
