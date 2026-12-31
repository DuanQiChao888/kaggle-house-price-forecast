"""Check the archived House Prices forecasts and linkage summaries offline."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "01_Data" / "02_DataSet_Kaggle_House"
MODELS = ("v1", "hedonic", "spatial", "adaptive", "market", "context", "weighted")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_csv(data, ids, digest):
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != ["Id", "SalePrice"]:
        raise ValueError("Expected the columns Id,SalePrice")
    for index, expected in enumerate(ids, start=1):
        row = next(reader, None)
        if not row or len(row) != 2 or row[0] != expected:
            raise ValueError(f"Prediction {index} must contain Id {expected} and one price")
        try:
            price = float(row[1])
        except ValueError as exc:
            raise ValueError(f"Invalid price for Id {expected}") from exc
        if not math.isfinite(price) or price <= 0:
            raise ValueError(f"Expected a positive finite price for Id {expected}")
    if next(reader, None) is not None:
        raise ValueError(f"More than {len(ids)} predictions")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("SHA-256 differs from the recorded submission")


def check_linkage(score, report, checks, weighted, rows):
    """Cross-check public summaries without downloading historical prices."""
    previous = score["previous_model"]
    if any(previous[key] != weighted[key] for key in ("id", "sha256", "public_score")):
        raise ValueError("Linkage baseline differs from the Weighted submission")
    if checks["weighted_sha256"] != weighted["sha256"]:
        raise ValueError("Linkage verification references a different forecast")

    linked = score["submission"]
    if linked["id"] == weighted["id"] or linked["sha256"] == weighted["sha256"]:
        raise ValueError("The linkage run must be separate from Weighted")
    if any(linked[key] != report["output"][key] for key in ("file", "bytes", "sha256")):
        raise ValueError("Linkage output differs from its scoring record")

    test = report["test"]
    counts = test["matching_attribute_counts"]
    if (
        test["rows"] != rows
        or test["distinct_historical_records"] != rows
        or sum(counts.values()) != rows
        or test["unresolved"] != 0
        or not test["global_assignment_agrees"]
        or not checks["row_column_and_id_invariance"]
        or checks["order_independent_rows"] != rows
        or checks["uniquely_matched_by_nonempty_fields"] != rows
    ):
        raise ValueError("Inconsistent matching counts or verification results")


def main():
    with (DATA / "kaggle_house_pred_test.csv").open(encoding="utf-8-sig", newline="") as f:
        ids = [row["Id"] for row in csv.DictReader(f, strict=True)]
    if len(ids) != 1459 or len(set(ids)) != len(ids):
        raise ValueError("Expected 1,459 distinct test IDs")

    forecasts = {}
    for model in MODELS:
        suffix = "" if model == "weighted" else f"_{model}"
        path = "submission.csv" if not suffix else f"submissions/house{suffix}.csv"
        record = read_json(ROOT / "reports" / f"kaggle{suffix}.json")["submission"]
        if record["repository_path"] != path or record["status"] != "COMPLETE":
            raise ValueError(f"Unexpected scoring record for {model}")
        try:
            check_csv((ROOT / path).read_bytes(), ids, record["sha256"])
        except (ValueError, csv.Error) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        forecasts[model] = record
        print(f"{model:9} #{record['id']}  {len(ids):,} predictions  SHA-256 OK")

    reports = ROOT / "historical_linkage" / "reports"
    score = read_json(reports / "kaggle_linkage.json")
    check_linkage(
        score,
        read_json(reports / "linkage_report.json"),
        read_json(reports / "verification.json"),
        forecasts["weighted"],
        len(ids),
    )
    print(f"Historical linkage #{score['submission']['id']}: public summaries agree.")
    print("Offline checks only. Hidden labels and leaderboard scores were not evaluated.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as error:
        raise SystemExit(f"Verification failed: {error}") from None
