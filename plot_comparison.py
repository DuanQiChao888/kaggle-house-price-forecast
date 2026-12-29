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
    reports = [read(f"kaggle{k}.json") for k in ("_v1", "_hedonic", "_spatial", "")]
    score = np.array([float(r["submission"]["public_score"]) for r in reports])
    rank = [r["leaderboard"]["official_rank"] for r in reports]
    oof = pd.read_csv(ROOT / "oof_v2.csv")
    check = read("validation_v2.json")["protocols"]["final_check"]
    truth = np.exp(oof.log_target.to_numpy()) / 1000
    est = np.exp(oof[["adaptive_" + s for s in check["runs"]]].mean(axis=1).to_numpy()) / 1000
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
    fig = plt.figure(figsize=(13.2, 5.85), facecolor="white")
    fig.add_artist(
        Line2D([0.508, 0.508], [0.105, 0.945], transform=fig.transFigure, lw=1, color=GRAY)
    )
    for pos, title, sub in [
        (0.046, "Kaggle public scores", "Log RMSE  /  lower is better"),
        (
            0.564,
            "Predicted vs. actual price",
            f"{len(oof):,} held-out homes  /  three 5-fold runs  /  log scales",
        ),
    ]:
        fig.text(pos, 0.904, title, size=19, weight="bold")
        fig.text(pos, 0.852, sub, size=11.5, color=SUB)
    ax = fig.add_axes([0.090, 0.214, 0.373, 0.548])
    ax.set_ylim(0.1088, 0.12215)
    ax.set_xlim(-0.28, 3.28)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRAY, lw=0.85)
    ax.set_yticks([0.110, 0.113, 0.116, 0.119, 0.122])
    ax.tick_params(length=0, pad=8, labelsize=10.5)
    ax.set_xticks(range(4), ["v1", "Hedonic", "Spatial", "Adaptive"])
    ax.plot(range(4), score, color=BLUE, lw=2.5, zorder=2, solid_capstyle="round")
    for i, (value, r) in enumerate(zip(score, rank)):
        color = TEAL if i == 3 else INK
        ax.scatter(
            i,
            value,
            s=148 if i == 3 else 90,
            color=TEAL if i == 3 else BLUE,
            edgecolors="white",
            lw=2,
            zorder=4,
        )
        ax.annotate(
            f"{value:.5f}",
            (i, value),
            xytext=(22 if i == 1 else 0, 14),
            textcoords="offset points",
            ha="center",
            color=color,
            size=12,
            weight="bold",
            bbox=dict(fc="white", edgecolor="none", pad=0.3),
        )
        ax.annotate(
            f"#{r}",
            (i, value),
            xytext=(-11 if i == 0 else 0, -21),
            textcoords="offset points",
            ha="center",
            color=color,
            weight="bold" if i == 3 else "normal",
            size=11,
            bbox=dict(fc="white", edgecolor="none", pad=0.3),
        )
    ax.get_xticklabels()[-1].set_color(TEAL)
    ax.get_xticklabels()[-1].set_weight("bold")
    fig.text(
        0.046,
        0.054,
        f"{1 - score[-1] / score[0]:.2%} lower error",
        size=12.5,
        weight="bold",
        color=TEAL,
    )
    fig.text(0.202, 0.054, "Ranks recorded at submission time", size=10.6, color=SUB)
    ax = fig.add_axes([0.623, 0.238, 0.33, 0.54])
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
        0.93,
        "Dashed line = exact price",
        size=10,
        transform=ax.transAxes,
        color=SUB,
        bbox=dict(fc="white", edgecolor="none", pad=1),
    )
    fig.text(
        0.564,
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
