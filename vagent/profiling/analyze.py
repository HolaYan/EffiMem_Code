"""Motivation figures + tables (docs/agent-runtime-architecture.md §6.6).

    python -m vagent.profiling.analyze runs/<run_a> [runs/<run_b> ...] --out figures/

Writes PNGs (static paper figures) and a CSV table behind every figure (the table view).
Colors: validated 8-slot categorical palette (fixed order, never cycled); one y-axis per panel.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

# 15 ledger categories folded into <= 8 display groups (a 9th hue is never generated)
GROUPS = {
    "fixed prefix (system, tools, template, task)": ["system_prompt", "tool_schema", "template_overhead",
                                                     "task_instruction"],
    "harness-injected": ["harness_injected"],
    "current observation": ["obs_current_image", "obs_current_text"],
    "history images": ["hist_image"],
    "history text obs / tool results": ["hist_text_obs", "hist_tool_result"],
    "history actions / reasoning": ["hist_action", "hist_reasoning"],
    "memory injected": ["memory_injected"],
    "unmatched (should be ~0)": ["unmatched_image", "unmatched_text"],
}


def _style(ax, title=None, xlabel=None, ylabel=None):
    from matplotlib.ticker import MaxNLocator
    ax.set_facecolor(SURFACE)
    if xlabel and "index" in xlabel:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=8)


def _end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7, color=INK2)


def load_run(run_dir: Path) -> dict:
    calls = pd.read_parquet(run_dir / "calls.parquet") if (run_dir / "calls.parquet").exists() \
        else pd.read_json(run_dir / "calls.jsonl", lines=True)
    agent = calls[calls.usage_id == "agent"].sort_values(["episode_id", "t_start"]).copy()
    agent["call_idx"] = agent.groupby("episode_id").cumcount()
    eps = [json.load(open(p)) for p in (run_dir / "episodes").glob("*.json")]
    scores = json.load(open(run_dir / "scores.json")) if (run_dir / "scores.json").exists() else {}
    man = json.load(open(run_dir / "manifest.json")) if (run_dir / "manifest.json").exists() else {}
    label = f"{scores.get('dataset', '?')} | {man.get('serve', {}).get('served_model_name', '?')} | {man.get('run', {}).get('policy', '?')}"
    return {"dir": run_dir, "calls": agent, "all_calls": calls, "episodes": eps, "scores": scores, "label": label}


def _support(df: pd.DataFrame, frac: float = 0.1) -> pd.DataFrame:
    """Keep call indices reached by enough episodes to make a mean meaningful."""
    n_ep = df.episode_id.nunique()
    cnt = df.groupby("call_idx").episode_id.nunique()
    keep = cnt[cnt >= max(2 if n_ep > 1 else 1, frac * n_ep)].index
    return df[df.call_idx.isin(keep)]


def fig_tokens_per_step(runs, out: Path):
    fig, axes = plt.subplots(len(runs), 2, figsize=(10, 3.2 * len(runs)), squeeze=False, facecolor=SURFACE)
    rows = []
    for r, (ax1, ax2) in zip(runs, axes):
        df = _support(r["calls"])
        g = df.groupby("call_idx").agg(logical=("prompt_tokens", "mean"), computed=("computed_prompt_tokens", "mean"),
                                        n=("episode_id", "nunique")).reset_index()
        cum = df.sort_values("call_idx").groupby("episode_id")[["prompt_tokens", "computed_prompt_tokens"]].cumsum()
        df = df.assign(cum_logical=cum.prompt_tokens, cum_computed=cum.computed_prompt_tokens)
        gc = df.groupby("call_idx")[["cum_logical", "cum_computed"]].mean().reset_index()
        for ax, (cols, ttl) in ((ax1, (("logical", "computed"), "input tokens per call")),
                                (ax2, (("cum_logical", "cum_computed"), "cumulative input tokens"))):
            src = g if ax is ax1 else gc
            for i, (c, name) in enumerate(zip(cols, ("logical (prompt)", "computed (prompt - cached)"))):
                ax.plot(src.call_idx, src[c], color=SERIES[i], lw=2, label=name)
                if len(src):
                    _end_label(ax, src.call_idx.iloc[-1], src[c].iloc[-1], name.split(" ")[0])
            _style(ax, f"{r['label']}\n{ttl}", "agent call index within episode", "tokens")
        ax1.legend(fontsize=7, frameon=False, labelcolor=INK2)
        rows.append(g.assign(run=r["label"]).merge(gc, on="call_idx"))
    fig.tight_layout()
    fig.savefig(out / "fig1_tokens_per_step.png", dpi=160)
    pd.concat(rows).to_csv(out / "fig1_tokens_per_step.csv", index=False)
    plt.close(fig)


def fig_category_share(runs, out: Path):
    fig, axes = plt.subplots(len(runs), 1, figsize=(9, 3.4 * len(runs)), squeeze=False, facecolor=SURFACE)
    rows = []
    for r, (ax,) in zip(runs, axes):
        df = _support(r["calls"])
        parts = {}
        for gname, cats in GROUPS.items():
            cols = [f"seg_tokens.{c}" for c in cats if f"seg_tokens.{c}" in df]
            parts[gname] = df[cols].clip(lower=0).sum(axis=1) if cols else 0
        comp = pd.DataFrame(parts)
        comp["call_idx"] = df.call_idx.values
        mean = comp.groupby("call_idx").mean()
        share = mean.div(mean.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        ax.stackplot(share.index, *[share[c] for c in share.columns], colors=SERIES[:len(share.columns)],
                     labels=share.columns, edgecolor=SURFACE, linewidth=0.8)
        ax.set_ylim(0, 1)
        _style(ax, f"{r['label']}\nshare of input tokens by component", "agent call index within episode", "share")
        ax.legend(fontsize=7, frameon=False, labelcolor=INK2, loc="center left", bbox_to_anchor=(1.01, 0.5))
        rows.append(share.reset_index().assign(run=r["label"]))
    fig.tight_layout()
    fig.savefig(out / "fig2_category_share.png", dpi=160)
    pd.concat(rows).to_csv(out / "fig2_category_share.csv", index=False)
    plt.close(fig)


def fig_cache(runs, out: Path):
    rows = []
    for r in runs:
        c = r["calls"]
        p, k = c.prompt_tokens.sum(), c.cached_tokens.fillna(0).sum()
        rows.append({"run": r["label"], "prefix_cache_hit_rate": k / p if p else np.nan,
                     "logical_over_computed": p / (p - k) if p - k else np.nan,
                     "cached_reported": c.cached_tokens.notna().any()})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 0.6 + 0.5 * len(t)), facecolor=SURFACE)
    ax.barh(t.run, t.prefix_cache_hit_rate.fillna(0), color=SERIES[0], height=0.5)
    for i, row in t.iterrows():
        txt = "cached_tokens NOT reported" if not row.cached_reported else \
            f"{row.prefix_cache_hit_rate:.0%} hit · logical/computed = {row.logical_over_computed:.1f}x"
        ax.annotate(txt, (row.prefix_cache_hit_rate if row.cached_reported else 0, i), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7, color=INK2)
    ax.set_xlim(0, 1.25)
    _style(ax, "prefix-cache hit rate (agent calls)", "cached / prompt tokens")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "fig3_cache_hit.png", dpi=160)
    t.to_csv(out / "fig3_cache_hit.csv", index=False)
    plt.close(fig)


def fig_acc_vs_length(runs, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), facecolor=SURFACE)
    rows = []
    for i, r in enumerate(runs[:8]):
        e = pd.DataFrame([{"length": (x.get("extra") or {}).get("length"), "score": x.get("score"),
                           "overflow": x.get("terminated_by") == "context_overflow"} for x in r["episodes"]])
        e = e.dropna(subset=["length"])
        if e.empty or e.score.isna().all():
            continue
        q = min(5, e.length.nunique())
        e["bin"] = pd.qcut(e.length, q=q, duplicates="drop") if q > 1 else e.length
        g = e.groupby("bin", observed=True).agg(length=("length", "median"), acc=("score", "mean"),
                                                overflow=("overflow", "mean"), n=("score", "size")).reset_index()
        axes[0].plot(g.length, g.acc, color=SERIES[i], lw=2, marker="o", ms=4, label=r["label"])
        axes[1].plot(g.length, g.overflow, color=SERIES[i], lw=2, marker="o", ms=4, label=r["label"])
        rows.append(g.assign(run=r["label"], bin=g.bin.astype(str)))
    _style(axes[0], "accuracy vs length", "doc pages / gold trajectory length (bin median)", "score")
    _style(axes[1], "context-overflow rate vs length", "doc pages / gold trajectory length (bin median)", "rate")
    for ax in axes:
        ax.set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=7, frameon=False, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(out / "fig4_acc_vs_length.png", dpi=160)
    if rows:
        pd.concat(rows).to_csv(out / "fig4_acc_vs_length.csv", index=False)
    plt.close(fig)


def fig_linked_steps(runs, out: Path):
    rows = []
    for r in runs:
        lk, nl = [], []
        for e in r["episodes"]:
            ss, linked = e.get("step_scores"), set(e.get("linked_steps") or [])
            if not ss:
                continue
            for sid, v in ss.items():
                (lk if sid in linked else nl).append(v)
        if lk or nl:
            rows.append({"run": r["label"], "linked_acc": np.mean(lk) if lk else np.nan, "n_linked": len(lk),
                         "unlinked_acc": np.mean(nl) if nl else np.nan, "n_unlinked": len(nl)})
    if not rows:
        return
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 1.4 + 0.6 * len(t)), facecolor=SURFACE)
    y = np.arange(len(t))
    ax.barh(y - 0.17, t.unlinked_acc, height=0.3, color=SERIES[0], label="steps without long-range link")
    ax.barh(y + 0.17, t.linked_acc, height=0.3, color=SERIES[1], label="steps with long-range link")
    for yy, v, n in list(zip(y - 0.17, t.unlinked_acc, t.n_unlinked)) + list(zip(y + 0.17, t.linked_acc, t.n_linked)):
        ax.annotate(f"{v:.2f} (n={n})", (0 if np.isnan(v) else v, yy), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK2)
    ax.set_yticks(y, t.run)
    ax.set_xlim(0, 1.25)
    _style(ax, "AndroTMem: action accuracy by dependency", "step accuracy")
    ax.legend(fontsize=7, frameon=False, labelcolor=INK2, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig5_linked_steps.png", dpi=160)
    t.to_csv(out / "fig5_linked_steps.csv", index=False)
    plt.close(fig)


def fig_cost(runs, out: Path):
    rows = []
    for r in runs:
        lat = r["calls"].groupby("episode_id").latency_s.sum()
        for e in r["episodes"]:
            rows.append({"run": r["label"], "episode_id": e["episode_id"], "wall_s": e.get("wall_s"),
                         "llm_latency_s": lat.get(e["episode_id"], np.nan)})
    t = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.8 + 0.5 * len(runs)), facecolor=SURFACE)
    for ax, col, ttl in ((axes[0], "wall_s", "episode wall-clock (s)"),
                         (axes[1], "llm_latency_s", "sum of LLM latency per episode (s, GPU-time proxy)")):
        data = [t[t.run == r["label"]][col].dropna().values for r in runs]
        bp = ax.boxplot(data, orientation="horizontal", widths=0.4, patch_artist=True, showfliers=True)
        for b in bp["boxes"]:
            b.set(facecolor=SERIES[0], edgecolor=SERIES[0], alpha=0.35)
        for m in bp["medians"]:
            m.set(color=INK, lw=1.5)
        ax.set_yticks(range(1, len(runs) + 1), [r["label"] for r in runs])
        _style(ax, ttl)
        ax.grid(axis="x", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(out / "fig6_cost.png", dpi=160)
    t.to_csv(out / "fig6_cost.csv", index=False)
    plt.close(fig)


def health_table(runs, out: Path):
    rows = [{"run": r["label"], **{k: v for k, v in (r["scores"].get("health") or {}).items()
                                   if not isinstance(v, (dict, list))},
             **{f"metric.{k}": v for k, v in (r["scores"].get("metrics") or {}).items() if not isinstance(v, (dict, list))}}
            for r in runs]
    pd.DataFrame(rows).to_csv(out / "health_and_scores.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [load_run(Path(p)) for p in a.runs]
    runs = [r for r in runs if len(r["calls"])]
    for fn in (fig_tokens_per_step, fig_category_share, fig_cache, fig_acc_vs_length, fig_linked_steps, fig_cost,
               health_table):
        fn(runs, out)
    print(f"wrote figures + tables to {out}")


if __name__ == "__main__":
    main()
