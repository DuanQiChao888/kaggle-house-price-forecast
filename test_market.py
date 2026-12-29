"""Tests of training-only comparables, temporal validation and archived scores."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ames.features import exceptional
from ames.kernels import design_frame
from ames.locations import CACHE, KEYS
from ames.market import VARIANTS, market_predictions
from ames.weighting import sale_parameters
from audit_matches import audit, match_counts, random_value_control
from check_stability import paired_resampling, stability
from evaluate_market import (
    CONFIRM,
    FORECAST,
    FRESH,
    METHODS,
    WEIGHT_CHECK,
    jobs,
    scores,
)
from kaggle_house_price_pred import DATA_DIR, load_data, validate_submission
from train import generate_submission, train_predict

ROOT = Path(__file__).resolve().parent


class MarketTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = load_data(DATA_DIR)
        cls.x = cls.train.drop(columns=["SalePrice", "Id"])
        cls.y = np.log(cls.train.SalePrice.to_numpy())
        cls.report = json.loads((ROOT / "reports/market_validation.json").read_text())
        cls.oof = pd.read_csv(ROOT / "reports/market_oof.csv", dtype={"run": str})

    def test_market_inputs(self):
        for name in ["Id", "SalePrice"]:
            bad = self.x.iloc[:20].assign(**{name: 0})
            with self.assertRaisesRegex(ValueError, "no Id or SalePrice"):
                market_predictions(bad, self.y[:20], bad, 42, {})
        with self.assertRaisesRegex(ValueError, "coordinates"):
            market_predictions(self.x, self.y, self.x.iloc[:1], 42, None)
        with self.assertRaises(ValueError):
            train_predict(DATA_DIR, CACHE, adaptive=True, market=True)

    def test_market_query_independence_and_fallback(self):
        # Include low-condition, regular and large partial sales in a shuffled batch.
        normal = self.x[~exceptional(self.x)]
        x = normal.iloc[:160]
        q = normal.iloc[[205, 200]].copy()
        q.iloc[0, q.columns.get_loc("OverallCond")] = 3
        q = pd.concat([q, self.x[exceptional(self.x)]])
        lookup = pd.concat([x, q])[KEYS].fillna(0)
        lookup["Latitude"] = 42.0 + np.arange(len(lookup)) * 0.0001
        lookup["Longitude"] = -93.61
        with threadpool_limits(limits=1):
            a = market_predictions(x, self.y[x.index], q, 19, lookup, variants=VARIANTS)
            b = market_predictions(x, self.y[x.index], q.iloc[[1]], 19, lookup, variants=VARIANTS)
        np.testing.assert_allclose(a.iloc[1], b.iloc[0], rtol=0, atol=1e-8)
        for key in VARIANTS:
            self.assertEqual(a[key].iloc[0], a.market.iloc[0])
        self.assertEqual(a.market.iloc[0], a.peers_only.iloc[0])
        self.assertEqual(a.market.iloc[1], a.unguarded.iloc[1])
        partial = x.index[x.SaleCondition.eq("Partial")]
        for key in VARIANTS:
            np.testing.assert_allclose(a[key].iloc[2:], a.market.iloc[2:])
        np.testing.assert_allclose(a.market.iloc[2:], self.y[partial].mean())
        self.assertTrue(a.peer_weight.iloc[2:].eq(0).all())

    def test_modeling_assumptions(self):
        frame = design_frame(self.x)
        shift, sd = sale_parameters(frame)
        self.assertTrue(np.isfinite(shift).all() and np.isfinite(sd).all())
        self.assertGreater(sd.min(), 0)
        # Same house, different sale conditions. No prices involved.
        f = frame.iloc[[0, 0, 0]].reset_index(drop=True)
        f["SaleType"] = "WD"
        f["SaleCondition"] = ["Normal", "Family", "Abnorml"]
        shift, sd = sale_parameters(f)
        self.assertGreater(shift[0], shift[1])
        self.assertGreater(shift[0], shift[2])
        self.assertLess(sd[0], sd[1])
        self.assertLess(sd[0], sd[2])

    def test_random_labels_are_an_audit_only(self):
        expected = json.loads((ROOT / "reports/match_counts.json").read_text())
        result = random_value_control(self.x)
        self.assertEqual(result["exact_recoveries"], len(self.x))
        self.assertEqual(result["linked_log_rmse"], 0)
        self.assertGreater(result["shuffled_log_rmse"], 0)
        self.assertAlmostEqual(
            result["shuffled_log_rmse"], expected["random_value_control"]["shuffled_log_rmse"]
        )
        for frame in (self.train, self.x.assign(Id=1), self.x.iloc[[0, 0]]):
            with self.assertRaises(ValueError):
                random_value_control(frame)

    def test_context_is_a_separate_experiment(self):
        report = json.loads((ROOT / "reports/kaggle_context.json").read_text())
        entry = report["submission"]
        path = ROOT / entry["repository_path"]
        validate_submission(pd.read_csv(path), self.test)
        self.assertEqual(entry["status"], "COMPLETE")
        blob = path.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(blob).hexdigest(), entry["sha256"])
        self.assertIsNone(report["leaderboard"]["individual_submission_rank"])
        self.assertNotEqual(report["leaderboard"]["leaderboard_submission_id"], entry["id"])
        self.assertLess(float(report["previous_best_score"]), float(entry["public_score"]))
        for model in ("weighted", "context", "market", "adaptive", "spatial", "unknown"):
            with self.assertRaises(ValueError):
                generate_submission(model, cache=None)

    def test_aggregate_matches(self):
        expected = json.loads((ROOT / "reports/match_counts.json").read_text())
        q = self.test.drop(columns="Id")
        self.assertEqual(match_counts(q, self.x, list(self.x)), expected["train_features_for_test"])
        if (ROOT / CACHE).exists():
            actual = audit(DATA_DIR, ROOT / CACHE)
            for key in ("location_candidates_for_train", "location_candidates_for_test"):
                self.assertEqual(actual[key], expected[key])

    def test_paired_neighborhood_resampling(self):
        saved = json.loads((ROOT / "reports/stability.json").read_text())
        actual = stability(DATA_DIR, ROOT / "reports/market_oof.csv")
        for key in ("market", "context", "weighted"):
            self.assertEqual(actual[key]["groups"], self.train.Neighborhood.nunique())
            self.assertAlmostEqual(saved[key]["rmse_change"], actual[key]["rmse_change"], places=10)
            quantiles = "change_quantiles_025_500_975"
            np.testing.assert_allclose(
                actual[key][quantiles], saved[key][quantiles], atol=1e-10, rtol=0
            )
        with self.assertRaises(ValueError):
            paired_resampling(self.train, self.oof.iloc[1:], WEIGHT_CHECK, "adaptive", "market")

    def test_splits_and_coverage(self):
        short = list(jobs(self.train, CACHE, DATA_DIR, short=True))
        self.assertEqual(len(short), 5 * len(FRESH + CONFIRM + WEIGHT_CHECK) + len(FORECAST))
        for label, fold, _, tr, va, *_ in short:
            rows = self.oof[(self.oof.run == label) & (self.oof.fold == fold)]
            np.testing.assert_array_equal(rows.Id, self.train.Id.iloc[va])
            self.assertEqual(len(np.intersect1d(tr, va)), 0)
            if label == "forward":
                self.assertLess(self.x.YrSold.iloc[tr].max(), fold)
                self.assertTrue(self.x.YrSold.iloc[va].eq(fold).all())
                self.assert_scores(self.report["forward_by_year"][str(fold)], rows)
        prev = pd.read_csv(ROOT / "reports/oof_v2.csv")
        self.assertEqual(self.oof.groupby(["run", "fold"]).ngroups, self.report["folds"])
        self.assertFalse(self.oof.duplicated(["run", "Id"]).any())
        self.assertEqual(set(self.oof.run), set(self.report["runs"]))
        for key, f in self.oof.groupby("run"):
            ids = self.train.Id
            if key == "forward":
                ids = ids[self.x.YrSold.isin(FORECAST)]
            np.testing.assert_array_equal(f.Id, ids)
            np.testing.assert_allclose(f.log_target, self.y[ids.index], atol=1e-10, rtol=0)
            if key not in {str(i) for i in FRESH + CONFIRM + WEIGHT_CHECK} | {"forward"}:
                np.testing.assert_array_equal(f.fold, prev["fold_" + key])
                np.testing.assert_allclose(f.adaptive, prev["adaptive_" + key], rtol=0, atol=1e-10)
            self.assert_scores(self.report["runs"][key], f)

    def assert_scores(self, expected, frame):
        self.assertEqual(set(expected), set(METHODS))
        for key, value in scores(frame).items():
            self.assertAlmostEqual(expected[key], value, places=10)

    def test_stored_estimates_and_paired_metrics(self):
        f = self.oof
        self.assertTrue(np.isfinite(f.drop(columns="run").values).all())
        self.assertTrue(f.peer_weight.between(0, 0.12).all())
        condition = self.train.set_index("Id").OverallCond
        guard = f.Id.map(condition).le(4)
        for key in VARIANTS:
            np.testing.assert_array_equal(f[key][guard], f.market[guard])
        np.testing.assert_array_equal(f.market[guard], f.peers_only[guard])
        np.testing.assert_array_equal(f.time_only[guard], f.adaptive[guard])
        np.testing.assert_array_equal(f.market[~guard], f.unguarded[~guard])
        for group in self.report["protocols"].values():
            a = f[f.run.isin(group["runs"])].groupby("Id").mean(numeric_only=True)
            self.assertEqual(len(a), group["rows"])
            self.assert_scores(group["log_rmse"], a)
            low = a[condition.reindex(a.index).le(4)]
            self.assertEqual(len(low), group["condition_1_to_4"]["rows"])
            self.assert_scores(group["condition_1_to_4"]["log_rmse"], low)


if __name__ == "__main__":
    unittest.main()
