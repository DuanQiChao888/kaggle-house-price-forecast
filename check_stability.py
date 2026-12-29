"""Check whether small validation gains depend on which neighborhoods are sampled."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_market import CONFIRM, FRESH, WEIGHT_CHECK
from kaggle_house_price_pred import DATA_DIR, load_data


def paired_resampling(train, oof, runs, before, after):
    """Resample entire neighborhoods in pairs, keeping fitted predictions fixed."""
    block = oof[oof.run.isin([str(v) for v in runs])]
    truth = train.set_index("Id").sort_index()
    if (
        block.duplicated(["run", "Id"]).any()
        or len(block) != len(runs) * len(train)
        or not block.Id.isin(truth.index).all()
    ):
        raise ValueError("Expected one prediction per training house and split")
    frame = block.groupby("Id")[[before, after]].mean()
    sq = frame.sub(np.log(truth.SalePrice), axis=0).pow(2)
    if not np.isfinite(sq.values).all():
        raise ValueError("Predictions must be finite")
    totals = sq.assign(count=1).groupby(truth.Neighborhood).sum().values
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(totals), size=(20000, len(totals)))
    sample = totals[draws].sum(axis=1)
    delta = np.sqrt(sample[:, 1] / sample[:, 2]) - np.sqrt(sample[:, 0] / sample[:, 2])
    score = np.sqrt(sq.mean())
    return {
        "before": before,
        "after": after,
        "seeds": list(runs),
        "rows": len(frame),
        "groups": len(totals),
        "draws": len(draws),
        "rmse_change": float(score[after] - score[before]),
        "change_quantiles_025_500_975": np.quantile(delta, [0.025, 0.5, 0.975]).tolist(),
    }


def stability(data_dir, path):
    train, _ = load_data(data_dir)
    oof = pd.read_csv(path, dtype={"run": str})
    return {
        "unit": "Neighborhood",
        "seed": 42,
        "note": "Fixed out-of-fold predictions. These ranges describe sensitivity to the mix of neighborhoods.",
        "market": paired_resampling(train, oof, FRESH, "adaptive", "market"),
        "weighted": paired_resampling(train, oof, WEIGHT_CHECK, "market", "weighted"),
        "context": paired_resampling(train, oof, CONFIRM, "market", "context"),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--oof", type=Path, default=Path("reports/market_oof.csv"))
    args = p.parse_args()
    print(json.dumps(stability(args.data_dir, args.oof), indent=2, allow_nan=False))
