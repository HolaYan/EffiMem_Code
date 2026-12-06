"""ContextPolicy -> OpenHands condenser adapter (docs/agent-runtime-architecture.md §7). NoOp = identity on the View."""
from __future__ import annotations

import time
from typing import Any

from pydantic import PrivateAttr


def policy_condenser(policy):
    from openhands.sdk.context.condenser import CondenserBase

    class PolicyCondenser(CondenserBase):
        _policy: Any = PrivateAttr(default=None)

        def condense(self, view, agent_llm=None):
            t0 = time.perf_counter()
            try:
                return self._policy.filter_view(view)
            finally:   # v8: controller overhead per call (paper-draft efficiency protocol)
                pol = self._policy
                pol.controller_s = float(getattr(pol, "controller_s", 0.0)) + (time.perf_counter() - t0)
                pol.controller_calls = int(getattr(pol, "controller_calls", 0)) + 1

    c = PolicyCondenser()
    c._policy = policy
    return c
