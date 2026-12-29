"""Compare the original, hedonic and spatial estimators on identical held-out houses."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost
from ames.estimators import WEIGHTS, predict_log
from ames.features import exceptional
from ames.locations import CACHE, locations, read_lookup
from kaggle_house_price_pred import DATA_DIR, load_data, log_rmse, run_fold
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from threadpoolctl import threadpool_limits
from train import CHECK, DEVELOPMENT, SEEDS, parallel_map

MODELS = ("v1", "hedonic", "spatial", "adaptive")
FINAL_CHECK = (6517, 10339, 22543)
PROTOCOLS = {
    "development": [str(s) for s in DEVELOPMENT],
    "extra_splits": [str(s) for s in CHECK],
    "final_check": [str(s) for s in FINAL_CHECK],
    "year": ["year"],
    "neighborhood": ["neighborhood"],
    "coordinate": ["coordinate"],
}


def splits(train, lookup):
    """Random CV plus three stress tests. Leave-one-year-out is not forward prediction."""
    for seed in SEEDS + FINAL_CHECK:
        yield str(seed), seed, KFold(5, shuffle=True, random_state=seed).split(train)
    yield "year", 1202, LeaveOneGroupOut().split(train, groups=train.YrSold)
    yield "neighborhood", 2441, GroupKFold(5).split(train, groups=train.Neighborhood)
    coords = locations(train, lookup)
    groups = coords.groupby(["Longitude", "Latitude"]).ngroup()
    yield "coordinate", 9127, GroupKFold(5).split(train, groups=groups)


def worker(task):
    name, number, seed, tr, va, data_dir, cache = task
    train, test = load_data(data_dir)
    x = train[test.drop(columns="Id").columns]
    y = np.log(train.SalePrice.to_numpy())
    valid = x.iloc[va]
    with threadpool_limits(limits=1):
        # The v1 API also predicts test prices. Give it a single unused feature row.
        v1 = run_fold(x, y, tr, va, valid.iloc[:1], seed, 1)[0]["ensemble"]
        a = predict_log(x.iloc[tr], y[tr], valid, seed)
        b = predict_log(x.iloc[tr], y[tr], valid, seed, read_lookup(cache))
    print(
        f"{name} fold {number}, n={len(va)}, adaptive {log_rmse(y[va], b.adaptive):.6f}", flush=True
    )
    return pd.DataFrame(
        {
            "fold": number,
            "v1": v1,
            "hedonic": a.ensemble.to_numpy(),
            "spatial": b.ensemble.to_numpy(),
            "adaptive": b.adaptive.to_numpy(),
        },
        index=va,
    )


def metrics(train, oof):
    # Native builds of the same XGBoost version can produce different v1 trees.
    # Keep compiler metadata but omit installation paths from public reports.
    build = xgboost.build_info()
    report = {
        "v1_xgboost_build": {
            k: build[k]
            for k in ("GCC_VERSION", "CUDA_VERSION", "USE_RMM", "USE_OPENMP")
            if k in build
        },
        "target": "natural log of SalePrice",
        "rows": len(train),
        "weights": WEIGHTS,
        "environment": {
            "python": platform.python_version(),
            **{
                k: version(k)
                for k in (
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "catboost",
                    "xgboost",
                    "threadpoolctl",
                )
            },
        },
        "runs": {},
        "protocols": {},
    }

    def scores(keys, mask):
        return {
            m: log_rmse(oof.log_target[mask], oof[[m + "_" + k for k in keys]].mean(axis=1)[mask])
            for m in MODELS
        }

    all_rows = np.ones(len(train), dtype=bool)
    for key in sum(PROTOCOLS.values(), []):
        report["runs"][key] = {
            "oof_log_rmse": scores([key], all_rows),
            "folds": [
                {"fold": int(f), "rows": int(len(rows)), "log_rmse": scores([key], rows.index)}
                for f, rows in oof.groupby("fold_" + key)
            ],
        }
    masks = {
        "ordinary_size_or_nonpartial": ~exceptional(train),
        "quality_1_to_4": train.OverallQual <= 4,
        "outside_commercial_zone": train.MSZoning.ne("C (all)"),
        "normal_sale": train.SaleCondition == "Normal",
    }
    for name, keys in PROTOCOLS.items():
        report["protocols"][name] = {
            "runs": keys,
            "oof_log_rmse": scores(keys, all_rows),
            "subsets": {
                label: {"rows": int(mask.sum()), "oof_log_rmse": scores(keys, mask)}
                for label, mask in masks.items()
            },
        }
    return report


def evaluate(data_dir, cache, jobs):
    train, _ = load_data(data_dir)
    tasks = []
    for name, seed, folds in splits(train, read_lookup(cache)):
        for i, (tr, va) in enumerate(folds):
            tasks.append((name, i + 1, seed + i, tr, va, data_dir, cache))
    parts = parallel_map(worker, tasks, jobs)
    out = pd.DataFrame({"Id": train.Id, "log_target": np.log(train.SalePrice.to_numpy())})
    for name in dict.fromkeys(task[0] for task in tasks):
        split = pd.concat(
            [part for part, task in zip(parts, tasks) if task[0] == name]
        ).sort_index()
        if not split.index.equals(out.index) or not np.isfinite(split.values).all():
            raise ValueError(f"Missing, repeated or nonfinite predictions in {name}")
        out = out.join(split.add_suffix("_" + name))
    return out, metrics(train, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--locations", type=Path, default=CACHE)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/comparison"))
    args = parser.parse_args()
    oof, report = evaluate(args.data_dir, args.locations, args.jobs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    oof.to_csv(
        args.output_dir / "oof_v2.csv", index=False, float_format="%.12f", lineterminator="\n"
    )
    (args.output_dir / "validation_v2.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, data in report["protocols"].items():
        print(name, {k: round(v, 6) for k, v in data["oof_log_rmse"].items()})


if __name__ == "__main__":
    main()
