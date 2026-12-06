"""Learned allocation controller (v11, 2026-10-29; paper-draft sec/3_method.tex §predictor / §cost / §planner).

    features.py    one feature vector per candidate replacement (slot i, move r) from planning-time information only;
                   shared by the label trainer and the live policy, so train and deployment see the same inputs
    predictor.py   the signed-loss head d_psi (small MLP on those features) and the multi-item residual J_omega;
                   `python -m vagent.controller.predictor train` fits them on vagent.labels output
    cost_model.py  the serving-cost profile g_xi (prefill from uncached tokens, reads from output load), fitted
                   on recorded calls.jsonl rows of the same reader / GPU
The policy that uses them is vagent/memory/history_learned.py (hist_learned).
"""
