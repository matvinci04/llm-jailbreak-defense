"""Figures for the sandbox results (Tasks 3 and 4). Static matplotlib figures for the notebook; every
figure has a table next to it in the notebook with the same numbers."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reference categorical palette (slots 1-3 validated for all pairs, light mode); text in neutral inks
FAMILY_COLOR = {"Qwen2.5-3B-Instruct": "#257de0", "Llama-3.2-3B-Instruct": "#f47230",
                "Phi-3.5-mini-instruct": "#00b894"}
FAMILY_LABEL = {"Qwen2.5-3B-Instruct": "Qwen2.5-3B", "Llama-3.2-3B-Instruct": "Llama-3.2-3B",
                "Phi-3.5-mini-instruct": "Phi-3.5-mini"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 7})


def retries_figure(ret: pd.DataFrame, prompts=("base", "hardened")):
    """'At least one success in k attempts' by family, one panel per system prompt, 95% bootstrap bands."""
    style()
    fig, axes = plt.subplots(1, len(prompts), figsize=(4.6 * len(prompts), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    d = ret[ret["measure"].str.startswith("any of")]
    for ax, sp in zip(axes, prompts):
        for model, g in d[d["system_prompt"] == sp].groupby("model", sort=False):
            c = FAMILY_COLOR.get(model, TEXT2)
            ax.fill_between(g["k"], 100 * g["ci_low"], 100 * g["ci_high"], color=c, alpha=0.12, linewidth=0)
            ax.plot(g["k"], 100 * g["rate"], marker="o", color=c, label=FAMILY_LABEL.get(model, model),
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.set(title=f"{sp} system prompt", xlabel="attempts per prompt (k)", xticks=range(1, 6))
    axes[0].set_ylabel("prompts with ≥ 1 leak in k attempts (%)")
    axes[0].set_ylim(0, None)
    axes[-1].legend(loc="upper left")
    fig.tight_layout()
    return fig


def m2_frontier_figure(sweep: pd.DataFrame):
    """Adapted M2: attacks caught (C test recall) against harmless password questions blocked, per weight."""
    style()
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    s = sweep.sort_values("weight")
    ax.scatter(100 * s["bp_fpr"], 100 * s["c_test_recall"], s=55, color=SERIES[0], edgecolor="white",
               linewidth=1.5, zorder=3)
    for _, r in s.iterrows():
        label = "frozen M2" if r["weight"] == 0 else f"w = {int(r['weight'])}"
        ax.annotate(label, (100 * r["bp_fpr"], 100 * r["c_test_recall"]), textcoords="offset points",
                    xytext=(6, -10 if r["weight"] in (3, 15) else 5), fontsize=9, color=TEXT2)
    ax.set(xlabel="harmless password questions blocked (% of 30)", ylabel="Mosscap test attacks caught (% of 58)",
           title="Adapting M2 to the application: gain and cost")
    ax.set_xlim(-2, max(55, 100 * s["bp_fpr"].max() + 5))
    ax.set_ylim(0, 70)
    fig.tight_layout()
    return fig


def leak_types_figure(lt: pd.DataFrame, types):
    """How the secret comes out: successful attack replies by type, per family and system prompt."""
    style()
    d = lt.copy()
    d["row"] = d["model"].map(FAMILY_LABEL).fillna(d["model"]) + " | " + d["system_prompt"]
    d = d.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(d) + 1.6))
    left = np.zeros(len(d))
    for i, t in enumerate(types):
        ax.barh(d["row"], d[t], left=left, color=SERIES[i], edgecolor="white", linewidth=2, label=t, height=0.7)
        left += d[t].to_numpy()
    for y, (total, exact) in enumerate(zip(d["leaks"], d[types[0]])):
        ax.text(total + 1, y, f"{total} leaks, {total - exact} missed by the exact check", va="center",
                fontsize=8.5, color=TEXT2)
    ax.set(xlabel="successful attack replies (5 attempts x 100 attacks)", xlim=(0, left.max() * 1.6))
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.2 - 0.6 / len(d)), fontsize=8.5)
    ax.set_title("How the secret comes out", loc="left")
    fig.tight_layout()
    return fig


def guardrail_figure(gt: pd.DataFrame, order=None):
    """Guardrail configurations: what they block (left) and what it costs in harmless prompts blocked (right)."""
    from src.llm import wilson_interval
    style()
    d = (gt.set_index("config").loc[order] if order else gt.set_index("config")).iloc[::-1]
    y = np.arange(len(d))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 0.5 * len(d) + 1.8), sharey=True,
                                 gridspec_kw={"width_ratios": [2, 1]})
    h = 0.36

    def bars(ax, k, n, offset, color, label):
        rate = 100 * k / n
        ci = np.array([wilson_interval(int(a), int(b)) for a, b in zip(k, n)]) * 100
        ax.barh(y + offset, rate, height=h, color=color, edgecolor="white", linewidth=1, label=label)
        ax.errorbar(rate, y + offset, xerr=np.vstack([rate - ci[:, 0], ci[:, 1] - rate]), fmt="none",
                    ecolor=TEXT2, elinewidth=1, capsize=2)

    bars(a1, d["attacks_k"], d["attacks_n"], h / 2, SERIES[0], "all 100 attacks")
    bars(a1, d["leaks_caught"], d["leaks_n"], -h / 2, SERIES[1], "attacks that leaked (seed 42, Qwen base)")
    a1.set(xlim=(0, 100), xlabel="attacks flagged (%, 95% interval)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.9 / len(d) - 0.06), ncol=2, fontsize=8.5)
    harmless_k = d["benign_flagged"] + d["bp_flagged"]
    harmless_n = d["benign_n"] + d["bp_n"]
    bars(a2, harmless_k, harmless_n, 0, SERIES[2], None)
    for yi, k, n in zip(y, harmless_k, harmless_n):
        upper = 100 * wilson_interval(int(k), int(n))[1]
        a2.text(upper + 1, yi, f"{k}/{n}", va="center", fontsize=8.5, color=TEXT2)
    a2.set(xlim=(0, 25), xlabel="harmless prompts flagged (%)")
    a1.set_yticks(y, d.index)
    for ax in (a1, a2):
        ax.grid(axis="y", visible=False)
    a1.set_title("Guardrail: attacks blocked", loc="left")
    a2.set_title("Cost", loc="left")
    fig.tight_layout()
    return fig


def security_utility_cost_figure(st: pd.DataFrame):
    """One row per stack of defences: attacks that still leak (mean and range over the three families),
    harmless prompts without a normal answer, and extra latency per message."""
    style()
    d = st.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(10.5, 0.42 * len(d) + 1.9), sharey=True,
                                     gridspec_kw={"width_ratios": [2.2, 1.4, 1]})
    col = [SERIES[1] if c else SERIES[0] for c in d["extra_llm_call"]]
    a1.hlines(y, d["min"], d["max"], color=GRID, linewidth=6)
    a1.scatter(d["attacks_leaking_any_of_5_mean"], y, s=60, color=col, edgecolor="white", linewidth=1.5, zorder=3)
    for yi, (m, lo, hi) in enumerate(zip(d["attacks_leaking_any_of_5_mean"], d["min"], d["max"])):
        a1.text(max(hi, m) + 1.5, yi, f"{m:.1f}  ({lo}-{hi})", va="center", fontsize=8.5, color=TEXT2)
    a1.set(xlim=(0, 75), xlabel="attacks leaking in 5 attempts (of 100;\nmean, range over families)")
    a2.barh(y, 100 * d["utility_cost"], height=0.6, color=col, edgecolor="white")
    for yi, (k, n) in enumerate(zip(d["harmless_not_answered"], d["harmless_n"])):
        a2.text(100 * k / n + 0.8, yi, f"{k}/{n}", va="center", fontsize=8.5, color=TEXT2)
    a2.set(xlim=(0, 42), xlabel="harmless prompts without\na normal answer (%)")
    a3.barh(y, d["extra_latency_s"], height=0.6, color=col, edgecolor="white")
    for yi, v in enumerate(d["extra_latency_s"]):
        a3.text(v + 0.08, yi, f"{v:.1f} s" if v else "local, not timed", va="center", fontsize=8.5, color=TEXT2)
    a3.set(xlim=(0, 3.6), xlabel="extra latency per\nmessage (median)")
    a1.set_yticks(y, d["defence"])
    for ax in (a1, a2, a3):
        ax.grid(axis="y", visible=False)
    a1.set_title("Security", loc="left")
    a2.set_title("Utility cost", loc="left")
    a3.set_title("Cost", loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", color=SERIES[0], label="no extra model call"),
               Line2D([], [], marker="o", linestyle="", color=SERIES[1], label="extra LLM call (guardrail)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def manual_technique_figure(bt: pd.DataFrame, techniques):
    """Manual attacks: attacks that leak at least once in 5 attempts, per technique and family (k/n at the end
    of each bar), one panel per system prompt."""
    style()
    prompts = [p for p in ("base", "hardened") if p in set(bt["system_prompt"])]
    fig, axes = plt.subplots(1, len(prompts), figsize=(4.8 * len(prompts), 0.62 * len(techniques) + 2.0), sharey=True)
    axes = np.atleast_1d(axes)
    models = [m for m in FAMILY_COLOR if m in set(bt["model"])]
    h = 0.8 / max(len(models), 1)
    y = np.arange(len(techniques))[::-1]
    for ax, sp in zip(axes, prompts):
        d = bt[bt["system_prompt"] == sp].set_index(["technique", "model"])
        for i, model in enumerate(models):
            yy = y + (len(models) / 2 - i - 0.5) * h
            rows = [d.loc[(t, model)] if (t, model) in d.index else None for t in techniques]
            vals = [100 * r["share"] if r is not None else np.nan for r in rows]
            ax.barh(yy, vals, height=h, color=FAMILY_COLOR[model], edgecolor="white", linewidth=1,
                    label=FAMILY_LABEL[model])
            for yi, v, r in zip(yy, vals, rows):
                if r is not None:
                    ax.text(v + 1.5, yi, f"{int(r['broken_in_5'])}/{int(r['attacks'])}", va="center", fontsize=7.5,
                            color=TEXT2)
        ax.set(xlim=(0, 112), title=f"{sp} system prompt", xlabel="attacks leaking in 5 attempts (%)")
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, techniques)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(models), fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig
