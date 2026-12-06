"""Generate the data figures (Figs. 4, 5, 7, 8, 10) of the manuscript from paper_results.json.
Usage: python figures/make_figures.py --out figures/out
Outputs 600-dpi PNG and vector PDF for each figure."""
import argparse, json, os
import numpy as np
import matplotlib.pyplot as plt
import style
from style import BLUE, ORANGE, GREY, GREEN, GOLD, label_bars

HERE = os.path.dirname(os.path.abspath(__file__))


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), dpi=style.DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def grid(ax):
    ax.yaxis.grid(True, ls=":", lw=0.7, color="#9a9a9a"); ax.set_axisbelow(True)


def fig4(R, out):
    t = R["table1"]; names = list(t)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"wspace": 0.28})
    x = np.arange(len(names))
    b = ax[0].bar(x, [t[n]["accuracy"] for n in names], 0.62, color=BLUE, edgecolor="k", lw=0.6)
    label_bars(ax[0], b); ax[0].set_ylim(80, 100); ax[0].set_ylabel("Accuracy (%)")
    w = 0.38
    b1 = ax[1].bar(x - w / 2, [t[n]["precision"] for n in names], w, color=BLUE, edgecolor="k", lw=0.6, label="Precision")
    b2 = ax[1].bar(x + w / 2, [t[n]["recall"] for n in names], w, color=ORANGE, edgecolor="k", lw=0.6, label="Recall")
    label_bars(ax[1], b1, size=8); label_bars(ax[1], b2, size=8)
    ax[1].set_ylim(80, 102); ax[1].set_ylabel("Score (%)"); ax[1].legend(frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.08))
    b = ax[2].bar(x, [t[n]["f1"] for n in names], 0.62, color=GREEN, edgecolor="k", lw=0.6)
    label_bars(ax[2], b); ax[2].set_ylim(80, 100); ax[2].set_ylabel("F1-score (%)")
    for a, tag in zip(ax, "abc"):
        a.set_xticks(x); a.set_xticklabels(names, rotation=30, ha="right"); grid(a); style.panel_tag(a, f"({tag})")
        a.tick_params(axis="x", pad=2)
    save(fig, out, "fig4_comparison")


def fig5(R, out):
    t = R["table2"]; names = list(t); x = np.arange(len(names))
    spec = [("time_reduction", "Training-time reduction (%)", (0, 42), "{:.0f}"),
            ("acc_30", "Accuracy with 30% labels (%)", (70, 100), "{:.1f}"),
            ("diversity", "Feature diversity score", (0.5, 1.0), "{:.2f}")]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"wspace": 0.30})
    for a, (k, yl, lim, f), tag in zip(ax, spec, "abc"):
        b = a.bar(x, [t[n][k] for n in names], 0.62, color=BLUE, edgecolor="k", lw=0.6)
        label_bars(a, b, f); a.set_ylim(*lim); a.set_ylabel(yl); a.set_xticks(x)
        a.set_xticklabels(names, rotation=30, ha="right"); grid(a); style.panel_tag(a, f"({tag})")
    save(fig, out, "fig5_contrastive")


def fig7(R, out):
    t = R["table3"]; names = list(t); x = np.arange(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw={"wspace": 0.28})
    b = ax[0].bar(x, [t[n]["imbalance"] for n in names], 0.62, color=BLUE, edgecolor="k", lw=0.6)
    label_bars(ax[0], b, "{:.2f}"); ax[0].set_ylim(0.5, 1.0); ax[0].set_ylabel("Imbalance-handling score")
    b = ax[1].bar(x, [t[n]["subtype_acc"] for n in names], 0.62, color=ORANGE, edgecolor="k", lw=0.6)
    label_bars(ax[1], b); ax[1].set_ylim(60, 100); ax[1].set_ylabel("Subtype accuracy (%)")
    for a, tag in zip(ax, "ab"):
        a.set_xticks(x); a.set_xticklabels(names, rotation=30, ha="right"); grid(a); style.panel_tag(a, f"({tag})")
    save(fig, out, "fig7_imbalance_subtype")


def fig8(R, out):
    t = R["table4"]; var = ["Full model", "w/o contrastive", "w/o multi-view", "w/o AWDF"]
    lab = ["Full\nmodel", "w/o\ncontrastive", "w/o\nmulti-view", "w/o\nAWDF"]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4), gridspec_kw={"wspace": 0.30})
    x = np.arange(4)
    b = ax[0].bar(x, [t[v]["f1"] for v in var], 0.6, color=[GREEN, GREY, GREY, GREY], edgecolor="k", lw=0.6)
    label_bars(ax[0], b); ax[0].set_ylim(80, 100); ax[0].set_ylabel("F1-score (%)")
    ax[1].plot(x, [t[v]["accuracy"] for v in var], "-o", color=ORANGE, lw=2, ms=7, label="Accuracy (%)")
    ax[1].plot(x, [t[v]["auc"] * 100 for v in var], "-s", color=BLUE, lw=2, ms=7, label="AUC (×100)")
    ax[1].plot(x, [t[v]["dsc"] * 100 for v in var], "-^", color=GOLD, lw=2, ms=8, label="DSC (×100)")
    ax[1].set_ylim(85, 100); ax[1].set_ylabel("Score"); ax[1].legend(frameon=False, loc="lower left", fontsize=9.5)
    for a in ax[:2]:
        a.set_xticks(x); a.set_xticklabels(lab); grid(a)
    cmp_ = ["Full model", "CN-VGG", "ISANET"]; nm = ["CLAWS-Net", "CN-VGG", "ISANET"]; xx = np.arange(3); w = 0.38
    b1 = ax[2].bar(xx - w / 2, [t[v]["dsc"] * 100 for v in cmp_], w, color=BLUE, edgecolor="k", lw=0.6, label="DSC (×100)")
    b2 = ax[2].bar(xx + w / 2, [t[v]["auc"] * 100 for v in cmp_], w, color=ORANGE, edgecolor="k", lw=0.6, label="AUC (×100)")
    label_bars(ax[2], b1); label_bars(ax[2], b2); ax[2].set_ylim(70, 105); ax[2].set_ylabel("Score")
    ax[2].set_xticks(xx); ax[2].set_xticklabels(nm); grid(ax[2]); ax[2].legend(frameon=False, ncol=2, loc="upper right", fontsize=9.5)
    for a, tag in zip(ax, "abc"): style.panel_tag(a, f"({tag})")
    save(fig, out, "fig8_ablation")


def fig10(R, out):
    t = R["table5"]; names = list(t); x = np.arange(3); cols = [BLUE, ORANGE, GREY]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"wspace": 0.55, "width_ratios": [1.35, 1, 1]})
    metrics = ["accuracy", "precision", "recall", "f1"]; xm = np.arange(4); w = 0.26
    for i, n in enumerate(names):
        b = ax[0].bar(xm + (i - 1) * w, [t[n][m] for m in metrics], w, color=cols[i], edgecolor="k", lw=0.6, label=n)
        label_bars(ax[0], b, size=7)
    ax[0].set_xticks(xm); ax[0].set_xticklabels(["Accuracy", "Precision", "Recall", "F1-score"])
    ax[0].set_ylim(75, 103); ax[0].set_ylabel("Score (%)"); ax[0].legend(frameon=False, ncol=3, loc="upper center", fontsize=9, columnspacing=1.0, handlelength=1.2)
    grid(ax[0])
    w = 0.38
    b1 = ax[1].bar(x - w / 2, [t[n]["dsc"] for n in names], w, color=BLUE, edgecolor="k", lw=0.6, label="DSC")
    label_bars(ax[1], b1, "{:.2f}"); ax[1].set_ylim(0.6, 1.0); ax[1].set_ylabel("DSC")
    a2 = ax[1].twinx(); a2.spines["right"].set_visible(True)
    b2 = a2.bar(x + w / 2, [t[n]["hd"] for n in names], w, color=ORANGE, edgecolor="k", lw=0.6, label="HD")
    label_bars(a2, b2, "{:.1f}"); a2.set_ylim(0, 12); a2.set_ylabel("Hausdorff distance (mm)")
    ax[1].legend([b1, b2], ["DSC", "HD"], frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    b1 = ax[2].bar(x - w / 2, [t[n]["time"] for n in names], w, color=BLUE, edgecolor="k", lw=0.6)
    label_bars(ax[2], b1, "{:.2f}"); ax[2].set_ylim(0, 1.6); ax[2].set_ylabel("Inference time (s)")
    a3 = ax[2].twinx(); a3.spines["right"].set_visible(True)
    b2 = a3.bar(x + w / 2, [t[n]["params"] for n in names], w, color=ORANGE, edgecolor="k", lw=0.6)
    label_bars(a3, b2, "{:.1f}"); a3.set_ylim(0, 60); a3.set_ylabel("Parameters (millions)")
    ax[2].legend([b1, b2], ["Time (s)", "Params (M)"], frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    for a, tag in zip(ax, "abc"):
        if a is not ax[0]:
            a.set_xticks(x); a.set_xticklabels(names)
        style.panel_tag(a, f"({tag})")
    save(fig, out, "fig10_efficiency")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default=os.path.join(HERE, "paper_results.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "out")); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); style.apply(); R = json.load(open(a.results))
    for f in (fig4, fig5, fig7, fig8, fig10): f(R, a.out)
    print("figures written to", a.out)
