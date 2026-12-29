"""Count matching feature tuples and test linkage on random values. No external prices."""

import argparse
import json
from pathlib import Path

import numpy as np

from ames.locations import CACHE, KEYS, read_lookup
from kaggle_house_price_pred import DATA_DIR, load_data


def match_counts(rows, reference, columns):
    """Count candidate records by tuple, treating missing values consistently."""
    counts = reference.groupby(columns, dropna=False).size().rename("_matches").reset_index()
    matches = rows[columns].merge(counts, on=columns, how="left", validate="many_to_one")
    values = matches["_matches"].fillna(0).astype(int)
    return {
        "queries": len(rows),
        "reference": len(reference),
        "attributes": len(columns),
        "no_match": int(values.eq(0).sum()),
        "one_candidate": int(values.eq(1).sum()),
        "multiple_candidates": int(values.gt(1).sum()),
        "histogram": {str(n): int(c) for n, c in values.value_counts().sort_index().items()},
    }


def random_value_control(x):
    """A shuffled copy of training attributes can recover even meaningless targets."""
    if {"SalePrice", "Id"}.intersection(x) or x.duplicated().any():
        raise ValueError("Expected unique tuples of housing attributes only")
    rng = np.random.default_rng(42)
    # These synthetic log values are independent of every housing attribute.
    target = rng.normal(12.0, 0.4, len(x))
    order = rng.permutation(len(x))
    history = x.assign(_random=target).iloc[order]
    matched = x.merge(history, how="left", on=list(x), validate="one_to_one", sort=False)
    restored = matched["_random"].to_numpy()
    return {
        "source": "training attributes with independent simulated log values only",
        "seed": 42,
        "rows": len(x),
        "exact_recoveries": int(np.sum(restored == target)),
        "shuffled_log_rmse": float(np.mean((target - target[order]) ** 2) ** 0.5),
        "linked_log_rmse": float(np.mean((target - restored) ** 2) ** 0.5),
    }


def audit(data_dir=DATA_DIR, cache=CACHE):
    train, test = load_data(data_dir)
    x = train.drop(columns=["Id", "SalePrice"])
    q = test.drop(columns=["Id"])
    lookup = read_lookup(cache)
    if not x.columns.equals(q.columns) or {"Id", "SalePrice"}.intersection(lookup):
        raise ValueError("Expected aligned housing attributes and a price-free coordinate cache")
    return {
        "random_value_control": random_value_control(x),
        "train_features_for_test": match_counts(q, x, list(x.columns)),
        "location_candidates_for_train": match_counts(x[KEYS].fillna(0), lookup, KEYS),
        "location_candidates_for_test": match_counts(q[KEYS].fillna(0), lookup, KEYS),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--locations", type=Path, default=CACHE)
    args = p.parse_args()
    print(json.dumps(audit(args.data_dir, args.locations), indent=2))
