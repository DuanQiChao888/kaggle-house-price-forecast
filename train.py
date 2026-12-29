"""Fit the House Prices ensemble on all training rows, one model per seed."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ames.estimators import WEIGHTS, predict_log
from ames.locations import CACHE, read_lookup
from ames.market import market_predictions
from kaggle_house_price_pred import DATA_DIR, load_data, validate_submission

DEVELOPMENT = (42, 2026)
CHECK = (711, 3109, 3587)
SEEDS = DEVELOPMENT + CHECK
MODELS = (*WEIGHTS, "adaptive", "market", "context", "weighted")


def parallel_map(func, tasks, jobs):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if jobs == 1:
        return list(map(func, tasks))
    with ProcessPoolExecutor(
        max_workers=min(jobs, len(tasks)), mp_context=get_context("spawn")
    ) as pool:
        return list(pool.map(func, tasks))


def fit_seed(task):
    data_dir, cache, seed, mode = task
    with threadpool_limits(limits=1):
        train, test = load_data(data_dir)
        x = test.drop(columns="Id")
        y = np.log(train.SalePrice.to_numpy())
        lookup = read_lookup(cache) if cache is not None else None
        if mode in ("market", "context", "weighted"):
            prediction = market_predictions(
                train[x.columns], y, x, seed, lookup, variants=() if mode == "market" else (mode,)
            )
        else:
            prediction = predict_log(train[x.columns], y, x, seed, lookup)
    print(f"Finished seed {seed}", flush=True)
    return prediction[mode].to_numpy()


def train_predict(data_dir, cache, seeds=SEEDS, jobs=1, adaptive=False, market=False):
    if market and adaptive:
        raise ValueError("Choose one of adaptive or market")
    name = "spatial" if cache is not None else "hedonic"
    if adaptive:
        name = "adaptive"
    elif market:
        name = "market"
    return generate_submission(name, data_dir, cache, seeds, jobs)


def generate_submission(model, data_dir=DATA_DIR, cache=CACHE, seeds=SEEDS, jobs=1):
    """Fit a named model and return a validated submission in test order."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model}")
    if model == "hedonic":
        cache = None
    elif cache is None:
        raise ValueError(f"The {model} model requires coordinates")
    mode = "ensemble" if model in WEIGHTS else model
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Expected unique non-negative seeds")
    if cache is not None:
        read_lookup(cache)
    _, test = load_data(data_dir)
    preds = parallel_map(fit_seed, [(data_dir, cache, s, mode) for s in seeds], jobs)
    submission = pd.DataFrame({"Id": test.Id, "SalePrice": np.exp(np.mean(preds, axis=0)).round(2)})
    validate_submission(submission, test)
    return submission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--locations", type=Path, default=CACHE)
    parser.add_argument("--model", choices=MODELS, default="weighted")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    submission = generate_submission(
        args.model, args.data_dir, args.locations, args.seeds, args.jobs
    )
    path = args.output or Path("outputs") / args.model / "submission.csv"
    path.parent.mkdir(exist_ok=True, parents=True)
    submission.to_csv(path, index=False, float_format="%.2f", lineterminator="\n")
    print(f"Wrote {len(submission)} rows to {path}")
    print("SHA-256", sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
