"""Tests of training-only comparables, temporal validation and archived scores."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ames.features import exceptional
from ames.locations import CACHE, KEYS
from ames.market import market_predictions
from audit_matches import audit, match_counts
from evaluate_market import FORECAST, FRESH, METHODS, jobs, scores
from kaggle_house_price_pred import DATA_DIR, load_data
from train import train_predict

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
            a = market_predictions(x, self.y[x.index], q, 19, lookup)
            b = market_predictions(x, self.y[x.index], q.iloc[[1]], 19, lookup)
        np.testing.assert_allclose(a.iloc[1], b.iloc[0], rtol=0, atol=1e-8)
        self.assertEqual(a.market.iloc[0], a.peers_only.iloc[0])
        self.assertEqual(a.market.iloc[1], a.unguarded.iloc[1])
        partial = x.index[x.SaleCondition.eq("Partial")]
        np.testing.assert_allclose(a.market.iloc[2:], self.y[partial].mean())
        self.assertTrue(a.peer_weight.iloc[2:].eq(0).all())

    def test_aggregate_matches(self):
        expected = json.loads((ROOT / "reports/match_counts.json").read_text())
        q = self.test.drop(columns="Id")
        self.assertEqual(match_counts(q, self.x, list(self.x)), expected["train_features_for_test"])
        if (ROOT / CACHE).exists():
            self.assertEqual(audit(DATA_DIR, ROOT / CACHE), expected)

    def test_splits_and_coverage(self):
        short = list(jobs(self.train, CACHE, DATA_DIR, short=True))
        self.assertEqual(len(short), 5 * len(FRESH) + len(FORECAST))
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
            if key not in {str(i) for i in FRESH} | {"forward"}:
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
