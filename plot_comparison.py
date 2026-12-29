"""Draw the public score history and genuinely out-of-fold estimates side by side."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parent / "reports"
INK = "#142d46"
SUB = "#49627a"
GRAY = "#dbe4eb"
TEAL = "#007c72"
BLUE = "#396f9e"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main():
    reports = [
        read(f"kaggle{k}.json")
        for k in ("_v1", "_hedonic", "_spatial", "_adaptive", "_market", "_context", "")
    ]
    score = np.array([float(r["submission"]["public_score"]) for r in reports])
    best = int(np.argmin(score))
    rank = [r["leaderboard"].get("official_rank") for r in reports]
    data = pd.read_csv(ROOT / "market_oof.csv", dtype={"run": str})
    check = read("market_validation.json")["protocols"]["weights"]
    oof = data[data.run.isin(check["runs"])].groupby("Id")[["log_target", "weighted"]].mean()
    truth = np.exp(oof.log_target.to_numpy()) / 1000
    est = np.exp(oof.weighted.to_numpy()) / 1000
    absolute = np.abs(est / truth - 1)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": SUB,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig = plt.figure(figsize=(14.8, 6.05), facecolor="white")
    fig.add_artist(
        Line2D([0.535, 0.535], [0.105, 0.945], transform=fig.transFigure, lw=1, color=GRAY)
    )
    for pos, title, sub in [
        (0.046, "Kaggle public scores", "Log RMSE  /  lower is better"),
        (
            0.576,
            "Predicted vs. actual price",
            f"{len(oof):,} held-out homes  /  Weighted, 3 × 5 folds  /  log scales",
        ),
    ]:
        fig.text(pos, 0.904, title, size=19, weight="bold")
        fig.text(pos, 0.852, sub, size=11.5, color=SUB)
    ax = fig.add_axes([0.077, 0.214, 0.426, 0.548])
    ax.set_ylim(0.1078, 0.12215)
    ax.set_xlim(-0.31, 6.34)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRAY, lw=0.85)
    ax.set_yticks([0.110, 0.113, 0.116, 0.119, 0.122])
    ax.tick_params(length=0, pad=8, labelsize=10)
    ax.set_xticks(
        range(len(score)), ["v1", "Hedonic", "Spatial", "Adaptive", "Market", "Context", "Weighted"]
    )
    ax.plot(range(len(score)), score, color=BLUE, lw=2.5, zorder=2, solid_capstyle="round")
    for i, (value, r) in enumerate(zip(score, rank)):
        color = TEAL if i == best else INK
        ax.scatter(
            i,
            value,
            s=148 if i == best else 90,
            color=TEAL if i == best else BLUE,
            edgecolors="white",
            lw=2,
            zorder=4,
        )
        ax.annotate(
            f"{value:.5f}",
            (i, value),
            xytext=(17 if i == 1 else 1, 14),
            textcoords="offset points",
            ha="center",
            color=color,
            size=10.8,
            weight="bold",
            bbox=dict(fc="white", edgecolor="none", pad=0.3),
        )
        ax.annotate(
            f"#{r}" if r is not None else "trial",
            (i, value),
            xytext=(-11 if i == 0 else 0, -21),
            textcoords="offset points",
            ha="center",
            color=color,
            weight="bold" if i == best else "normal",
            size=11,
            bbox=dict(fc="white", edgecolor="none", pad=0.3),
        )
    ax.get_xticklabels()[best].set_color(TEAL)
    ax.get_xticklabels()[best].set_weight("bold")
    fig.text(
        0.046,
        0.054,
        f"{1 - score[best] / score[0]:.2%} lower error",
        size=12.5,
        weight="bold",
        color=TEAL,
    )
    fig.text(0.202, 0.054, "Ranks shown for personal bests", size=10.6, color=SUB)
    ax = fig.add_axes([0.632, 0.238, 0.327, 0.54])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_axisbelow(True)
    grid = [40, 80, 160, 320, 640]
    ax.set_xticks(grid, [str(val) for val in grid])
    ax.set_yticks(grid, [str(val) for val in grid])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(27, 850)
    ax.set_ylim(27, 850)
    ax.grid(color=GRAY, lw=0.8)
    ax.tick_params(length=0, pad=6, labelsize=10)
    ax.scatter(truth, est, c=TEAL, s=11, alpha=0.36, edgecolors="none", rasterized=True)
    ax.plot([27, 850], [27, 850], lw=1.35, color=INK, ls=(0, (4, 3)), alpha=0.9)
    ax.set_xlabel("Actual price (USD thousands)", labelpad=8)
    ax.set_ylabel("Prediction (USD thousands)", labelpad=9)
    ax.text(
        0.032,
        0.925,
        "Dashed line = exact price",
        size=10,
        transform=ax.transAxes,
        color=SUB,
        bbox=dict(fc="white", edgecolor="none", pad=1),
    )
    fig.text(
        0.576,
        0.054,
        f"{np.median(absolute):.2%} median absolute percentage error",
        size=12.5,
        weight="bold",
        color=TEAL,
    )
    fig.savefig(ROOT / "results.png", dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
