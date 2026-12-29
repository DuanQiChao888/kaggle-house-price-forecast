"""Plot the published out-of-fold results. Only this figure needs matplotlib."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPORTS = Path(__file__).resolve().parent / "reports"


def main():
    df = pd.read_csv(REPORTS / "oof_log.csv")
    scores = json.loads((REPORTS / "metrics.json").read_text())["oof_log_rmse"]
    actual, predicted = np.exp(df.log_target) / 1000, np.exp(df.ensemble) / 1000
    text = "#18314f"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": text,
                         "axes.labelcolor": text, "xtick.color": text, "ytick.color": text,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False})
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.subplots_adjust(left=.08, right=.99, bottom=.15, top=.82, wspace=.36)
    ax.set_title("Out-of-fold predictions", loc="left", pad=31, weight="bold", fontsize=16)
    ax.text(0, 1.04, f"{len(df):,} homes  /  five folds  /  two split seeds", transform=ax.transAxes)
    ax.set_axisbelow(True)
    ax.grid(color="#e5ebf0")
    ax.scatter(actual, predicted, s=12, c="#007f84", alpha=.48, edgecolors="none")
    ax.plot([0, 800], [0, 800], lw=1.2, color=text, linestyle="--", label="Perfect prediction")
    ax.set(xlim=(0, 800), ylim=(0, 800), xlabel="Actual price ($ thousands)",
           ylabel="Predicted price ($ thousands)")
    ax.legend(loc="upper left", framealpha=1, edgecolor="white")
    bar.set_title("Validation error", loc="left", pad=31, weight="bold", fontsize=16)
    bar.text(0, 1.04, "Log RMSE  /  lower is better", transform=bar.transAxes)
    keys = ["ensemble", "xgboost", "elastic_net", "svr", "ridge"]
    bars = bar.barh(["Ensemble", "XGBoost", "ElasticNet", "RBF-SVR", "Ridge"],
                    [scores[k] for k in keys], height=.53,
                    color=["#007f84", "#557e99", "#88a8be", "#88a8be", "#88a8be"])
    bar.invert_yaxis()
    bar.bar_label(bars, fmt="%.6f", padding=7, fontsize=10)
    bar.set(xlim=(0, .185), xticks=[0, .05, .10, .15])
    bar.set_axisbelow(True)
    bar.grid(axis="x", color="#e5ebf0")
    for plot in (ax, bar):
        plot.tick_params(length=0, pad=7)
    fig.savefig(REPORTS / "validation.png", dpi=150, bbox_inches="tight", pad_inches=.25)


if __name__ == "__main__":
    main()
