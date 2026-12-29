"""Regression checks for price isolation, the spatial models and published results."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from ames.estimators import WEIGHTS, adapt_mix, predict_log
from ames.features import exceptional
from ames.locations import CACHE, COLUMNS, KEYS, download, locations, read_lookup
from evaluate import FINAL_CHECK, MODELS, metrics, splits
from kaggle_house_price_pred import DATA_DIR, load_data, validate_submission
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from train import SEEDS

ROOT = Path(__file__).resolve().parent


class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = load_data(DATA_DIR)
        cls.x = cls.train.drop(columns=["Id", "SalePrice"])
        cls.y = np.log(cls.train.SalePrice.to_numpy())

    def test_feature_contract(self):
        for label in ("Id", "SalePrice"):
            bad = self.x.iloc[:10].assign(**{label: 0})
            with self.assertRaises(ValueError):
                predict_log(bad, self.y[:10], bad, 42)
        with self.assertRaises(ValueError):
            predict_log(self.x.iloc[:2], [np.nan, 0], self.x.iloc[2:3], 42)

    def test_only_locations_come_from_external_data(self):
        self.assertEqual(len(KEYS), 10)
        self.assertEqual(set(COLUMNS.values()) - set(KEYS), {"Longitude", "Latitude"})
        for name in list(COLUMNS) + list(COLUMNS.values()):
            self.assertFalse("price" in name.lower() or "sale" in name.lower())
            self.assertNotIn(name, ("PID", "Id", "Order"))
        frames = self.x.iloc[[9, 5]].copy()
        data = frames[KEYS].copy().assign(Longitude=[-93.5, -93.6], Latitude=[42.0, 41.9])
        data = pd.concat([data, data.iloc[:1].assign(Longitude=-93.7)])
        coords = locations(frames, data)
        np.testing.assert_allclose(coords.Longitude, [-93.6, -93.6])
        np.testing.assert_allclose(coords.Latitude, [42.0, 41.9])
        np.testing.assert_array_equal(coords.index, frames.index)
        with self.assertRaises(ValueError):
            locations(frames, data.iloc[:1])

    def test_reject_whole_file_and_unverified_cache(self):
        with patch("requests.Session") as session:
            get = session.return_value.__enter__.return_value.get
            response = get.return_value.__enter__.return_value
            response.status_code = 200
            with self.assertRaisesRegex(ValueError, "range request"):
                download()
            self.assertTrue(get.call_args.kwargs["stream"])
            self.assertIn("Range", get.call_args.kwargs["headers"])
        with TemporaryDirectory() as d:
            dest = Path(d) / "bad.csv"
            with self.assertRaises(FileNotFoundError):
                read_lookup(dest)
            dest.write_text("SalePrice\n1\n")
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_lookup(dest)

    def test_large_partial_training_only(self):
        rare = exceptional(self.x)
        partial = self.x.SaleCondition.eq("Partial").to_numpy()
        self.assertEqual(rare.sum(), 2)
        self.assertTrue((~rare & partial).any())
        for rows, group in [
            (np.ones(len(rare), bool), rare),
            (~rare, partial & ~rare),
            (~partial, ~partial),
        ]:
            out = predict_log(self.x[rows], self.y[rows], self.x[rare], seed=14)
            np.testing.assert_allclose(out.to_numpy(), self.y[group].mean())
        self.assertTrue((~rare & self.x.GrLivArea.gt(4000)).any())

    def test_adaptive_weights_are_convex(self):
        samples = self.x.iloc[:4].copy()
        samples["OverallQual"] = [1, 5, 7, 8]
        samples["OverallCond"] = [1, 5, 5, 9]
        samples["MSZoning"] = ["RL", "RM", "RL", "C (all)"]
        rows = []
        for name in WEIGHTS["spatial"]:
            parts = pd.DataFrame(0.0, index=range(len(samples)), columns=list(WEIGHTS["spatial"]))
            parts[name] = 1.0
            parts["ensemble"] = WEIGHTS["spatial"][name]
            rows.append(adapt_mix(samples, parts))
        weights = np.array(rows)
        self.assertTrue((weights >= -1e-14).all())
        np.testing.assert_allclose(weights.sum(axis=0), 1.0)
        np.testing.assert_allclose(weights[:, 3], [7 / 13, 6 / 13, 0.0, 0.0], atol=1e-14)

    def test_other_queries_do_not_change_prediction(self):
        # Synthetic coordinates keep the tests offline. No validation rows are used for fitting.
        subset = self.x.iloc[:124]
        lookup = subset[KEYS].fillna(0.0).copy()
        lookup["Latitude"] = 42.0 + np.arange(len(subset)) * 0.0001
        lookup["Longitude"] = -93.61
        a, b = subset.iloc[:120], subset.iloc[120:].copy()
        with threadpool_limits(limits=1):
            initial = predict_log(a, self.y[:120], b.iloc[:1], 19, lookup)
            b.loc[b.index[1:], "Neighborhood"] = "__unknown__"
            b.loc[b.index[1:], "LotFrontage"] = 1e6
            changed = predict_log(a, self.y[:120], b, 19, lookup)
        np.testing.assert_allclose(initial.iloc[0], changed.iloc[0], rtol=0, atol=1e-8)
        self.assertTrue(np.isfinite(changed.to_numpy()).all())

    def test_submission_history(self):
        latest = None
        for suffix in ("_v1", "_hedonic", "_spatial", "_adaptive", "_market", ""):
            report = json.loads((ROOT / f"reports/kaggle{suffix}.json").read_text())
            s, board = report["submission"], report["leaderboard"]
            path = ROOT / s["repository_path"]
            data = path.read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), s["sha256"])
            validate_submission(pd.read_csv(path), self.test)
            self.assertEqual(s["status"], "COMPLETE")
            self.assertEqual(s["id"], board["leaderboard_submission_id"])
            self.assertIn(
                {"rank": board["official_rank"], "score": s["public_score"]},
                board["reference_scores"],
            )
            self.assertEqual(
                board["top_percent"], round(100 * board["official_rank"] / board["ranked_teams"], 2)
            )
            if latest is not None:
                self.assertEqual(latest, report["previous_best_score"])
            latest = s["public_score"]

    def test_oof_folds_and_scores(self):
        oof = pd.read_csv(ROOT / "reports/oof_v2.csv")
        saved = json.loads((ROOT / "reports/validation_v2.json").read_text())
        np.testing.assert_array_equal(oof.Id, self.train.Id)
        np.testing.assert_allclose(oof.log_target, self.y, atol=1e-10, rtol=0)
        self.assertTrue(np.isfinite(oof.values).all())
        for seed in SEEDS + FINAL_CHECK:
            for i, (_, va) in enumerate(
                KFold(5, shuffle=True, random_state=seed).split(self.train), 1
            ):
                self.assertTrue((oof[f"fold_{seed}"].iloc[va] == i).all())
        for name, groups in [("neighborhood", self.x.Neighborhood), ("year", self.x.YrSold)]:
            self.assertTrue((oof["fold_" + name].groupby(groups).nunique() == 1).all())
        if (ROOT / CACHE).exists():
            for key, _, folds in splits(self.train, read_lookup(ROOT / CACHE)):
                for i, (_, va) in enumerate(folds, 1):
                    self.assertTrue((oof["fold_" + key].iloc[va] == i).all())
        recalculated = metrics(self.train, oof)
        for group in ("runs", "protocols"):
            self.assertEqual(set(saved[group]), set(recalculated[group]))
            for name, run in saved[group].items():
                for m in MODELS:
                    expected = run["oof_log_rmse"][m]
                    self.assertAlmostEqual(
                        expected, recalculated[group][name]["oof_log_rmse"][m], places=10
                    )


if __name__ == "__main__":
    unittest.main()
