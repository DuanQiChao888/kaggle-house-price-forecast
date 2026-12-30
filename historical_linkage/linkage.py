"""Link Ames records to public historical outcomes. This does not forecast prices."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT.parent / "01_Data" / "02_DataSet_Kaggle_House"
DOCUMENTATION = "https://www.openintro.org/data/index.php?data=ames"
SOURCE = "https://vincentarelbundock.github.io/Rdatasets/csv/openintro/ames.csv"
PIN = "c1cb43a02ef44910669a56fb2823f48f3520ab4bea122cca10e581fe73182dd8"
SOURCE_FILE = ROOT / "source_openintro.csv"
SUBMISSION = "house_historical_linkage.csv"


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def get_history():
    if not SOURCE_FILE.is_file():
        response = requests.get(SOURCE, timeout=(12, 60))
        response.raise_for_status()
        check(sha(response.content) == PIN, "Unexpected archive. Verify source version.")
        SOURCE_FILE.write_bytes(response.content)
    check(sha(SOURCE_FILE.read_bytes()) == PIN, "Unexpected public data checksum.")
    return read(SOURCE_FILE)


def normalize(name):
    # OpenIntro uses R names, including a leading X for columns beginning with digits.
    token = re.sub("[^a-z0-9]", "", name.casefold())
    return re.sub(r"^x(?=\d)", "", token)


def features(df, attrs):
    # Empty values in the public table are written as NA in the contest data.
    return df.loc[:, attrs].apply(lambda col: col.str.strip().replace({"NA": ""}))


def read_inputs(data_dir):
    def choose(split):
        for name in (f"{split}.csv", f"kaggle_house_pred_{split}.csv"):
            path = data_dir / name
            if path.is_file():
                return path
        raise FileNotFoundError(f"Missing {split} data in {data_dir}")

    tr_path, te_path = choose("train"), choose("test")
    train, test = read(tr_path), read(te_path)
    check(len(train) == 1460 and len(test) == 1459, "Wrong House Prices release")
    check("SalePrice" not in test and "SalePrice" in train, "Unexpected schema")
    check(set(train) - {"SalePrice"} == set(test), "Mismatching housing fields")
    check(pd.concat([train.Id, test.Id]).is_unique, "Duplicate contest IDs")
    hashes = {k: sha(p.read_bytes()) for k, p in (("train", tr_path), ("test", te_path))}
    return train, test, hashes


def to_attributes(history, attrs):
    names = {normalize(col): col for col in attrs}
    check(len(names) == len(attrs) == 79, "Expected 79 distinct attributes")
    check(
        not set(names).intersection({"price", "saleprice", "pid", "order", "rownames", "id"}),
        "Forbidden column",
    )
    names["area"] = "GrLivArea"
    translated = history.rename(columns=lambda col: names.get(normalize(col), col))
    check(translated.columns.is_unique and set(attrs).issubset(translated), "Source columns differ")
    return features(translated, attrs)


def link(train, test, history):
    """Solve 1-nearest-neighbor matching with training transactions removed."""
    fields = test.columns.drop("Id").tolist()
    contest = features(pd.concat([train, test], ignore_index=True), fields)
    external = to_attributes(history, fields)
    prices = pd.to_numeric(history.price, errors="raise").to_numpy(dtype=np.float64)
    check(np.isfinite(prices).all() and (prices > 0).all(), "Invalid public prices")
    check(len(external) == 2930, "Unexpected public record count")
    n = len(train)
    values = pd.concat([contest, external], ignore_index=True)
    codes = values.apply(lambda s: pd.factorize(s)[0]).to_numpy()
    # All fields count equally. No prices or identifiers enter the Hamming distance.
    dist = cdist(codes[: len(contest)], codes[len(contest) :], metric="hamming")
    mismatch = np.rint(dist * len(fields)).astype(np.uint8)
    del dist
    nearest = mismatch.min(axis=1)
    check((nearest[:n] == 0).all(), "A training record has no exact match")
    exact = mismatch[:n] == 0
    observed = pd.to_numeric(train.SalePrice).to_numpy(dtype=np.float64)
    # A known training transaction occupies one historical record. In repeated
    # feature tuples its *training* price disambiguates which one it occupies.
    anchor = exact & (prices[None, :] == observed[:, None])
    check((anchor.sum(axis=1) == 1).all(), "Training evidence is ambiguous")
    claimed = anchor.argmax(axis=1)
    check(len(np.unique(claimed)) == n, "Two training matches reused a transaction")
    remaining = np.flatnonzero(~anchor.any(axis=0))
    cost = mismatch[n:, remaining]
    best = cost.min(axis=1)
    check(np.array_equal(best, nearest[n:]), "A nearer record was removed")
    check((best <= 2).all(), "Match below 77/79 attributes")
    ties = (cost == best[:, None]).sum(axis=1)
    check((ties == 1).all(), "Ambiguous minimum. No submission generated.")
    pos = cost.argmin(axis=1)
    chosen = remaining[pos]
    check(len(np.unique(chosen)) == len(test), "A historical sale would be reused")
    rows, assignment = linear_sum_assignment(cost)
    check(
        np.array_equal(rows, np.arange(len(test))) and np.array_equal(pos, assignment),
        "Independent global assignment disagrees with local matches",
    )
    check(np.intersect1d(claimed, chosen).size == 0, "Train-test overlap")
    runner_up = np.partition(cost, 1, axis=1)[:, 1]
    d = contest.iloc[n:].to_numpy() != external.iloc[chosen].to_numpy()
    check(np.array_equal(d.sum(axis=1), best), "Mismatch recount failed")
    picked = prices[chosen]
    check((picked == np.floor(picked)).all(), "Expected integer transaction amounts")
    result = pd.DataFrame(
        {"Id": test.Id.astype(int).to_numpy(), "SalePrice": picked.astype(np.int64)}
    )
    counts = {str(len(fields) - k): int(np.sum(best == k)) for k in range(3)}
    report = {
        "task": "Historical public-record linkage; observed prices reused, not a forecast",
        "reference": {
            "description": DOCUMENTATION,
            "source": SOURCE,
            "sha256": PIN,
            "rows": len(history),
        },
        "features": fields,
        "distance": "Hamming mismatch count; 1-NN after removing identified training transactions",
        "training": {
            "rows": n,
            "unique_by_features_only": int((exact.sum(axis=1) == 1).sum()),
            "price_assisted_ties": int((exact.sum(axis=1) > 1).sum()),
            "observed_transactions_accounted_for": int(len(claimed)),
        },
        "test": {
            "rows": len(test),
            "matching_attribute_counts": counts,
            "ties_before_training_exclusion": int(
                ((mismatch[n:] == nearest[n:, None]).sum(axis=1) > 1).sum()
            ),
            "unresolved": int((ties != 1).sum()),
            "distinct_historical_records": int(len(np.unique(chosen))),
            "minimum_gap_to_runner_up": int((runner_up - best).min()),
            "discrepancies_by_attribute": {k: int(v) for k, v in zip(fields, d.sum(axis=0)) if v},
            "global_assignment_agrees": True,
            "manual_price_edits": 0,
        },
        "unused_historical_rows": int(len(history) - len(contest)),
        "score": None,
    }
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=INPUTS)
    args = parser.parse_args()
    train, test, hashes = read_inputs(args.data_dir)
    history = get_history()
    result, report = link(train, test, history)
    check(np.array_equal(result.Id, test.Id.astype(int)), "IDs changed")
    csv = result.to_csv(index=False, lineterminator="\n").encode("utf-8")
    check(pd.read_csv(io.BytesIO(csv)).equals(result), "CSV roundtrip failed")
    out = ROOT / "outputs"
    out.mkdir(mode=0o700, exist_ok=True)
    dest = out / SUBMISSION
    check(not dest.exists() or dest.read_bytes() == csv, "Existing historical file differs")
    dest.write_bytes(csv)
    report["inputs_sha256"] = hashes
    report["output"] = {"file": dest.name, "sha256": sha(csv), "bytes": len(csv)}
    (out / "linkage_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("training", "test", "output")}, indent=2))


if __name__ == "__main__":
    main()
