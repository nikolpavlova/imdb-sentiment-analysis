# Figures for the report
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIG_DIR, RESULTS_DIR

COLORS = {"Naive Bayes": "#257de0", "Logistic Regression": "#f47230", "Linear SVM": "#00b894",
          "NBSVM": "#f2a600", "BiLSTM": "#ee7fac"}
MARKERS = {"Naive Bayes": "o", "Logistic Regression": "s", "Linear SVM": "D", "NBSVM": "^", "BiLSTM": "v"}
TEXT, GRID = "#191919", "#e5e5e5"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#999999",
                     "axes.labelcolor": TEXT, "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


def learning_curve():
    df = pd.read_csv(RESULTS_DIR / "exp2_learning_curve.csv")
    g = df.groupby(["model", "n_train"])["accuracy"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(6.3, 3.4))
    for model in COLORS:
        d = g[g.model == model]
        if d.empty:
            continue
        ax.plot(d.n_train, 100 * d["mean"], color=COLORS[model], marker=MARKERS[model], lw=2, ms=6,
                label=model)
        if d["std"].fillna(0).max() > 0:
            ax.fill_between(d.n_train, 100 * (d["mean"] - d["std"]), 100 * (d["mean"] + d["std"]),
                            color=COLORS[model], alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_xticks([500, 1000, 2500, 5000, 10000, 20000])
    ax.set_xticklabels(["500", "1k", "2.5k", "5k", "10k", "20k"])
    ax.set_xlabel("Number of training reviews (log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.legend(frameon=False, ncol=3, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_learning_curve.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def preprocessing():
    df = pd.read_csv(RESULTS_DIR / "exp1_preprocessing_encoding_tuning.csv")
    a = df[df.part == "A"].pivot_table(index="setting", columns="model", values="accuracy")
    a = a.loc[sorted(a.index)]
    labels = [s.split(" ", 1)[1].replace("P2 +", "stop words (negations kept) +") for s in a.index]
    models = ["Naive Bayes", "Logistic Regression", "Linear SVM"]
    y = np.arange(len(a))
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    # dot plot, so the axis does not have to start at zero
    for m in models:
        ax.scatter(100 * a[m], y, color=COLORS[m], marker=MARKERS[m], s=42, label=m, zorder=3,
                   edgecolor="white", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Validation accuracy (%)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_preprocessing.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def cross_domain():
    p = RESULTS_DIR / "exp3_cross_domain.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    piv = df.pivot_table(index="target", columns="model", values="accuracy")
    order = [t for t in piv.index if t.startswith("IMDB")] + [t for t in piv.index if not t.startswith("IMDB")]
    piv = piv.loc[order]
    models = [m for m in COLORS if m in piv.columns]
    x = np.arange(len(piv))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    for i, m in enumerate(models):
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, 100 * piv[m], width=w - 0.02,
                      color=COLORS[m], label=m)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.0f}",
                    ha="center", va="bottom", fontsize=6.5, color="#666666")
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace(" (", "\n(") for t in piv.index], fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy (%)")
    ax.legend(frameon=False, ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_cross_domain.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def movie_level():
    p = RESULTS_DIR / "exp4_movie_level_per_movie.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.scatter(100 * df.true_share, 100 * df.pred_share, s=10, color="#257de0", alpha=0.45,
               edgecolor="white", linewidth=0.3)
    ax.plot([0, 100], [0, 100], color="#666666", lw=1, ls="--")
    ax.axhline(50, color="#bbbbbb", lw=0.8)
    ax.axvline(50, color="#bbbbbb", lw=0.8)
    ax.set_xlabel("True share of positive reviews (%)")
    ax.set_ylabel("Predicted share of positive reviews (%)")
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_movie_level.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    learning_curve()
    preprocessing()
    cross_domain()
    movie_level()
    print("Figures written to", FIG_DIR)
