from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "paper" / "figures"
D = HERE / "out"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
W = 5.15
FS = 1.25
TIERS = ["easy", "medium", "hard"]
SHORT = {"qwen3:8b": "qwen3:8b", "ministral-3:14b": "ministral-3:14b", "nemotron-3-nano:4b": "nemotron-3-nano:4b",
         "gemma4:26b": "gemma4:26b", "qwen3:14b": "qwen3:14b", "gemma4:12b": "gemma4:12b", "qwen3.5:4b": "qwen3.5:4b",
         "qwen3.5:9b": "qwen3.5:9b", "deepseek-r1:8b": "deepseek-r1:8b", "phi4-reasoning:plus": "phi4-reasoning:plus"}

plt.rcParams.update({"font.family": "Inter", "font.size": 7 * FS, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUT / f"{name}.pdf")


def latency_order():
    llm = pd.read_csv(D / "llm_decisions.csv")
    lat = llm[llm.condition == "C2"].set_index("model").latency_mean_s
    return lat.sort_values()


def fig_latency():
    prim, sp = pd.read_csv(D / "primary.csv"), pd.read_csv(D / "speedup.csv")
    lat = latency_order()
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.15), sharey=True)
    for ax, t in zip(axs, TIERS):
        ax.axhline(0, color=INK2, lw=0.6, zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.4, zorder=0)
        for m, L in lat.items():
            s = sp[(sp.model == m) & (sp.tier == t) & (sp.metric == "T_H")].set_index("k")
            if not s.empty:
                ks = [1, 2, 5, 10]
                ax.plot([s.loc[k, "latency_charged_s"] for k in ks], [s.loc[k, "diff"] for k in ks], color=ORANGE,
                        lw=0.6, alpha=0.6, zorder=2)
                for k in [2, 5, 10]:
                    ax.errorbar(s.loc[k, "latency_charged_s"], s.loc[k, "diff"], yerr=[[s.loc[k, "diff"] - s.loc[k, "lo"]],
                                [s.loc[k, "hi"] - s.loc[k, "diff"]]], fmt="o", ms=2.6, mfc="white", mec=ORANGE,
                                mew=0.8, ecolor=ORANGE, elinewidth=0.5, capsize=0, zorder=3)
            r = prim[(prim.family == "C2 - C0") & (prim.model == m) & (prim.tier == t) & (prim.metric == "T_H")].iloc[0]
            ax.errorbar(L, r["diff"], yerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", ms=3.4, color=BLUE,
                        mec="white", mew=0.5, elinewidth=0.6, capsize=0, zorder=4)
            nd = prim[(prim.family == "no-delay - C0") & (prim.model == m) & (prim.tier == t) &
                      (prim.metric == "T_H")].iloc[0]
            ax.errorbar(0, nd["diff"], yerr=[[nd["diff"] - nd.lo], [nd.hi - nd["diff"]]], fmt="o", ms=2.8,
                        color=AQUA, mec="white", mew=0.4, elinewidth=0.5, capsize=0, zorder=3, alpha=0.9)
        ax.set_xscale("symlog", linthresh=1, linscale=0.35)
        ax.set_xlim(-0.3, 420)
        ax.set_xticks([0, 1, 10, 100])
        ax.set_xticklabels(["0", "1", "10", "100"])
        ax.set_title(t.capitalize(), fontsize=7.5 * FS, color=INK, pad=3)
        if t == "easy":
            ax.set_ylabel("Completion time vs C0 (s)")
    axs[1].set_xlabel("Decision time charged per call (s)")
    ax = axs[2]
    for m, dx, dy, ha in [("phi4-reasoning:plus", -12, 4, "right"), ("deepseek-r1:8b", -8, 10, "right"),
                          ("qwen3:8b", -2, 16, "right")]:
        r = prim[(prim.family == "C2 - C0") & (prim.model == m) & (prim.tier == "hard") & (prim.metric == "T_H")].iloc[0]
        ax.annotate(SHORT[m], (lat[m], r["diff"]), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=5.8 * FS,
                    color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.4))
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=4, label="C2, decision time charged"),
         plt.Line2D([], [], marker="o", ls="-", lw=0.6, mfc="white", mec=ORANGE, color=ORANGE, ms=3.2,
                    label="modelled speed-up, k = 2, 5, 10"),
         plt.Line2D([], [], marker="o", ls="", color=AQUA, ms=3.4, label="no-delay counterfactual")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=6.5 * FS, handletextpad=0.3,
               columnspacing=1.2)
    fig.tight_layout(w_pad=0.6)
    save(fig, "res_latency")


def fig_hybrid():
    prim = pd.read_csv(D / "primary.csv")
    models = list(latency_order().index)
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.9), sharey=True)
    y = np.arange(len(models))[::-1]
    for i, (met, lab) in enumerate([("T_H", "Completion time difference (s)"), ("recovery", "Recovery time difference (s)")]):
        for j, t in enumerate(TIERS):
            ax = axs[i, j]
            ax.axvline(0, color=INK2, lw=0.6, zorder=1)
            ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
            for fam, col, off in [("hybrid - C0", BLUE, 0.17), ("hybrid - C1", ORANGE, -0.17)]:
                f = prim[(prim.family == fam) & (prim.tier == t) & (prim.metric == met)].set_index("model").loc[models]
                for yy, (_, r) in zip(y, f.iterrows()):
                    ax.plot([r.lo, r.hi], [yy + off] * 2, color=col, lw=0.8, zorder=2)
                    ax.plot(r["diff"], yy + off, "o", ms=3.2, mec=col, mew=0.8, mfc=col if r.reject else "white",
                            zorder=3)
            ax.set_yticks(y)
            ax.set_yticklabels([SHORT[m] for m in models], fontsize=6 * FS)
            ax.tick_params(axis="y", length=0)
            if i == 0:
                ax.set_title(t.capitalize(), fontsize=7.5 * FS, color=INK, pad=3)
            if j == 1:
                ax.set_xlabel(lab)
            ax.set_ylim(-0.6, len(models) - 0.4)
    h = [plt.Line2D([], [], marker="o", ls="-", lw=0.8, color=BLUE, ms=3.4, label="hybrid − C0 (rule-based)"),
         plt.Line2D([], [], marker="o", ls="-", lw=0.8, color=ORANGE, ms=3.4, label="hybrid − C1 (auction)"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=3.4,
                    label="open: not significant after Holm correction")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.035), fontsize=6.3 * FS, handletextpad=0.3,
               columnspacing=1.0)
    fig.tight_layout(h_pad=0.8, w_pad=0.5)
    save(fig, "res_hybrid")


def fig_robots():
    tw = pd.read_csv(D / "spare_rescuer_2x2.csv")
    sets = [("generator", "hard", "normal"), ("stress_gen", "hard", "stress"),
            ("fixed", "hard", "normal"), ("stress_fixed", "hard", "stress")]
    cfg = [("mean_full", "both robots", BLUE), ("mean_no_spare", "no spare (R4)", ORANGE),
           ("mean_no_rescuer", "no rescuer (RS)", AQUA), ("mean_neither", "neither", YELLOW)]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.3))
    x = np.array([0.0, 1.0, 2.3, 3.3])
    bw = 0.19
    for ax, met, lab, scale in [(axs[0], "complete", "Runs completed (%)", 100), (axs[1], "T_H", "Completion time $T_H$ (s)", 1)]:
        ax.grid(axis="y", color=GRID, lw=0.4, zorder=0)
        for k, (col_, name, c) in enumerate(cfg):
            vals = [tw[(tw.set == s) & (tw.tier == t) & (tw.metric == met)].iloc[0][col_] * scale for s, t, _ in sets]
            xs = x + (k - 1.5) * (bw + 0.012)
            ax.bar(xs, vals, bw, color=c, edgecolor="white", linewidth=0.6, zorder=2, label=name)
            for xx, v in zip(xs, vals):
                if v == 0:
                    ax.text(xx, 1.5, "0", ha="center", va="bottom", fontsize=5.8 * FS, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([s[2] for s in sets], fontsize=5.5 * FS)
        ax.tick_params(axis="x", length=0, pad=2)
        for xc, fam in [((x[0] + x[1]) / 2, "Generated"), ((x[2] + x[3]) / 2, "Fixed map")]:
            ax.text(xc, -0.13, fam, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6 * FS, color=INK)
        ax.set_ylabel(lab)
    axs[0].set_ylim(0, 105)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=6.5 * FS, handletextpad=0.4,
               columnspacing=1.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, "res_robots")


def fig_attribution():
    a = pd.read_csv(D / "attribution.csv").fillna({"model": ""})
    rows = [("hybrid, no guard", "LLM, no guard"), ("hybrid, guard", "LLM + guard"),
            ("random + guard", "random + guard"), ("local search + guard", "local search + guard"),
            ("auction C1", "auction C1"), ("exhaustive C1*", "exhaustive C1*")]
    mcol = {"qwen3:8b": BLUE, "ministral-3:14b": ORANGE, "nemotron-3-nano:4b": AQUA}
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.3), sharey=True)
    y = np.arange(len(rows))[::-1].astype(float)
    for i, (met, lab) in enumerate([("T_H", "Completion time minus C0 (s)"), ("recovery", "Recovery time minus C0 (s)")]):
        for j, t in enumerate(TIERS):
            ax = axs[i, j]
            ax.axvline(0, color=INK2, lw=0.6, zorder=1)
            for sep in (y[0] - 0.5, y[3] - 0.5):
                ax.axhline(sep, color=GRID, lw=0.6, ls=(0, (3, 2)), zorder=0)
            ax.grid(axis="x", color=GRID, lw=0.4, zorder=0)
            for yy, (cond, _) in zip(y, rows):
                f = a[(a.condition == cond) & (a.tier == t) & (a.metric == met)]
                if cond.startswith("hybrid"):
                    for k, (m, col) in enumerate(mcol.items()):
                        r = f[f.model == m].iloc[0]
                        off = 0.22 * (1 - k)
                        ax.plot([r.lo, r.hi], [yy + off] * 2, color=col, lw=0.8, zorder=2)
                        ax.plot(r["diff"], yy + off, "o", ms=3.0, color=col, mec="white", mew=0.4, zorder=3)
                else:
                    r = f.iloc[0]
                    ax.plot([r.lo, r.hi], [yy] * 2, color=INK, lw=0.9, zorder=2)
                    ax.plot(r["diff"], yy, "s", ms=3.2, color=INK, mec="white", mew=0.4, zorder=3)
            ax.set_yticks(y)
            ax.set_yticklabels([lab_ for _, lab_ in rows], fontsize=6 * FS)
            ax.tick_params(axis="y", length=0)
            ax.set_ylim(-0.6, len(rows) - 0.4)
            if i == 0:
                ax.set_title(t.capitalize(), fontsize=7.5 * FS, color=INK, pad=3)
            if j == 1:
                ax.set_xlabel(lab)
    h = [plt.Line2D([], [], marker="o", ls="-", lw=0.8, color=c, ms=3.2, label=m) for m, c in mcol.items()]
    h.append(plt.Line2D([], [], marker="s", ls="-", lw=0.9, color=INK, ms=3.2, label="no LLM"))
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.035), fontsize=6.3 * FS,
               handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(h_pad=0.8, w_pad=0.5)
    save(fig, "res_attribution")


if __name__ == "__main__":
    fig_latency()
    fig_hybrid()
    fig_robots()
    fig_attribution()
