"""Consistency checks for the record linkage case study. Requires no GPU."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from linkage import (
    INPUTS,
    ROOT,
    SUBMISSION,
    check,
    features,
    get_history,
    link,
    read_inputs,
    sha,
    to_attributes,
)

MODEL_HASH = "1ceeef21bb46b49a5cdf132783cdc733117606b321cf6d15c59f6774685f4653"


def verify(data_dir=INPUTS):
    train, test, _ = read_inputs(data_dir)
    history = get_history()
    actual = pd.read_csv(ROOT / "outputs" / SUBMISSION)
    audit = json.loads((ROOT / "outputs/linkage_report.json").read_text(encoding="utf-8"))
    blob = (ROOT / "outputs" / SUBMISSION).read_bytes()
    check(sha(blob) == audit["output"]["sha256"], "CSV checksum changed")
    check(
        actual.columns.tolist() == ["Id", "SalePrice"] and len(actual) == 1459, "Wrong CSV schema"
    )
    check(
        actual.Id.is_unique and np.array_equal(actual.Id, test.Id.astype(int)), "ID order differs"
    )
    check(
        (actual.SalePrice > 0).all() and np.isfinite(actual.SalePrice).all(), "Nonpositive amount"
    )

    def permute(data, seed):
        return data.sample(frac=1, random_state=seed).reset_index(drop=True)

    tr = permute(train, 73)
    q = permute(test, 144)
    # Replace all IDs and reverse attribute order; keep values for reordering outside the matcher.
    oldids = q.Id.to_numpy().astype(int)
    tr = tr.assign(Id=np.arange(len(tr)) + 20000)
    q = q.assign(Id=np.arange(len(q)) + 50000)
    alt, _ = link(tr, q[q.columns[::-1]], permute(history, 906))
    restored = alt.assign(Id=oldids).sort_values("Id").reset_index(drop=True)
    pd.testing.assert_frame_equal(actual.sort_values("Id").reset_index(drop=True), restored)

    fields = test.columns.drop("Id").tolist()
    full = to_attributes(history, fields)
    external_y = history.price.astype(int).to_numpy()
    observed = features(train, fields)

    # Independent join: remove known transactions by entire tuple and observed amount.
    known = set(zip(map(tuple, observed.to_numpy()), train.SalePrice.astype(int)))
    free = np.array(
        [(tuple(row), price) not in known for row, price in zip(full.to_numpy(), external_y)]
    )
    check(int(free.sum()) == len(history) - len(train), "Unexpected number of unused records")
    remaining = full.to_numpy()[free]
    amounts = external_y[free]
    qf = features(test, fields).to_numpy()
    # Use an inverted index, ignoring blanks only when they are absent in the query.
    index = {}
    for i, row in enumerate(remaining):
        for j, value in enumerate(row):
            index.setdefault((j, value), set()).add(i)
    supported = 0
    alone = 0
    ambiguous = Counter()
    for row, price in zip(qf, actual.SalePrice):
        parts = [index.get((j, v), set()) for j, v in enumerate(row) if v]
        pool = set.intersection(*parts)
        if len(pool) == 1:
            alone += 1
        else:
            ambiguous[str(len(pool))] += 1
        if any(amounts[i] == price for i in pool):
            supported += 1
    check(supported == len(actual), "Independent matching disagrees with submission")
    check(alone == len(actual), "Expected one candidate per nonempty query")
    record = json.loads((ROOT / "reports/kaggle_linkage.json").read_text(encoding="utf-8"))
    check(sha(blob) == record["submission"]["sha256"], "Mismatch with scored historical CSV")
    baseline = ROOT.parent / "submission.csv"
    check(baseline.is_file(), "Missing default prediction CSV")
    check(
        sha(baseline.read_bytes()) == MODEL_HASH == record["previous_model"]["sha256"],
        "Default model submission changed",
    )
    status = {
        "schema_and_hash_valid": True,
        "row_column_and_id_invariance": True,
        "order_independent_rows": len(restored),
        "matches_supported_by_all_nonempty_query_fields": supported,
        "uniquely_matched_by_nonempty_fields": alone,
        "other_candidate_counts": dict(ambiguous),
        "weighted_files_verified": [baseline.name],
        "weighted_sha256": MODEL_HASH,
        "note": "Checks agreement between record linkage methods. Does not verify hidden test outcomes.",
    }
    (ROOT / "outputs/verification.json").write_text(
        json.dumps(status, indent=2) + "\n", encoding="utf-8"
    )
    return status


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=INPUTS)
    print(json.dumps(verify(parser.parse_args().data_dir), indent=2))
