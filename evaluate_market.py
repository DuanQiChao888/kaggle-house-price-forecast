"""Paired model comparisons, including a train-past / predict-next-year check."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from ames.locations import CACHE, read_lookup
from ames.market import VARIANTS, market_predictions
from evaluate import PROTOCOLS, splits
from kaggle_house_price_pred import DATA_DIR, load_data, log_rmse
from train import parallel_map

FRESH = (1907, 5171, 8893)
CONFIRM = (3931, 6569, 9497)
WEIGHT_CHECK = (2129, 7867, 9199)
FORECAST = (2008, 2009, 2010)
METHODS = ("adaptive", "peers_only", "time_only", "unguarded", "market", *VARIANTS)


def jobs(train, cache, data_dir, short=False):
    for seed in WEIGHT_CHECK + FRESH + CONFIRM:
        for i, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=seed).split(train)):
            yield str(seed), i + 1, seed + i, tr, va, data_dir, cache
    for i, year in enumerate(FORECAST):
        tr = np.where(train.YrSold < year)[0]
        va = np.where(train.YrSold == year)[0]
        yield "forward", year, year + 1000, tr, va, data_dir, cache
    if not short:
        for label, seed, split in splits(train, read_lookup(cache)):
            for i, (tr, va) in enumerate(split):
                yield label, i + 1, seed + i, tr, va, data_dir, cache


def worker(task):
    label, fold, seed, tr, va, data_dir, cache = task
    train, test = load_data(data_dir)
    x = train[test.drop(columns="Id").columns]
    y = np.log(train.SalePrice.to_numpy())
    with threadpool_limits(limits=1):
        p = market_predictions(
            x.iloc[tr], y[tr], x.iloc[va], seed, read_lookup(cache), variants=VARIANTS
        )
    p.index = va
    p["fold"] = fold
    print(
        label,
        fold,
        len(va),
        round(log_rmse(y[va], p.adaptive), 7),
        round(log_rmse(y[va], p.market), 7),
        round(log_rmse(y[va], p.context), 7),
        round(log_rmse(y[va], p.weighted), 7),
        flush=True,
    )
    return label, p


def scores(frame):
    return {name: log_rmse(frame.log_target, frame[name]) for name in METHODS}


def evaluate(data_dir, cache, n_jobs, short=False):
    train, _ = load_data(data_dir)
    tasks = list(jobs(train, cache, data_dir, short))
    results = parallel_map(worker, tasks, n_jobs)
    runs = {}
    for label in dict.fromkeys(key for key, _ in results):
        f = pd.concat([v for key, v in results if key == label]).sort_index()
        expected = train.index[train.YrSold.isin(FORECAST)] if label == "forward" else train.index
        if not f.index.equals(expected) or not np.isfinite(f.to_numpy()).all():
            raise ValueError(f"Invalid coverage for {label}")
        f["Id"] = train.Id.loc[f.index]
        f["log_target"] = np.log(train.SalePrice.loc[f.index])
        runs[label] = f
    keys = {
        "fresh": [str(x) for x in FRESH],
        "confirmation": [str(x) for x in CONFIRM],
        "weights": [str(x) for x in WEIGHT_CHECK],
        "forward": ["forward"],
    }
    if not short:
        keys.update(PROTOCOLS)
    details = {
        "metric": "RMSE of natural log prices",
        "folds": len(tasks),
        "runs": {name: scores(frame) for name, frame in runs.items()},
        "forward_by_year": {
            str(year): scores(part) for year, part in runs["forward"].groupby("fold")
        },
        "protocols": {},
    }
    for label, group in keys.items():
        f = runs[group[0]].copy()
        for name in METHODS:
            f[name] = sum(runs[g][name] for g in group) / len(group)
        cond = train.OverallCond.loc[f.index]
        details["protocols"][label] = {
            "runs": group,
            "rows": len(f),
            "log_rmse": scores(f),
            "condition_1_to_4": {
                "rows": int((cond <= 4).sum()),
                "log_rmse": scores(f.loc[cond <= 4]),
            },
        }
        print(label, {k: round(v, 7) for k, v in scores(f).items()})
    out = pd.concat([f.assign(run=label) for label, f in runs.items()], ignore_index=True)
    return details, out[["run", "fold", "Id", "log_target", *METHODS, "peer_weight"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--locations", type=Path, default=CACHE)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument(
        "--short", action="store_true", help="Only run new random splits and forward tests"
    )
    p.add_argument("--output-dir", type=Path, default=Path("outputs/market_validation"))
    a = p.parse_args()
    details, out = evaluate(a.data_dir, a.locations, a.jobs, a.short)
    a.output_dir.mkdir(exist_ok=True, parents=True)
    (a.output_dir / "metrics.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n"
    )
    out.to_csv(a.output_dir / "oof.csv", index=False, float_format="%.12f", lineterminator="\n")


if __name__ == "__main__":
    main()
