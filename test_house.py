"""Fast integration and artifact checks. Run with python -m unittest -v."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

import kaggle_house_price_pred as house


ROOT = Path(__file__).resolve().parent


class HouseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = house.load_data(house.DATA_DIR)

    def test_submission(self):
        current = pd.read_csv(ROOT / 'submission.csv')
        house.validate_submission(current, self.test)
        for bad in (current.iloc[::-1], current.assign(SalePrice=150000),
                    current.assign(SalePrice=np.inf), current.assign(SalePrice=0),
                    current.drop(columns='Id')):
            with self.assertRaises(ValueError):
                house.validate_submission(bad, self.test)

    def test_holdout_isolation(self):
        # Changing held-out labels and the entire test sample must not affect validation.
        train = self.train.iloc[:180]
        x = train.drop(columns=['Id', house.TARGET])
        y = np.log(train.SalePrice.to_numpy())
        tr, va = np.arange(160), np.arange(160, 180)
        test = self.test.iloc[:8][x.columns].copy()
        with threadpool_limits(limits=1):
            original, _ = house.run_fold(x, y, tr, va, test, seed=42, threads=1)
            y[va] += 10
            test['LotFrontage'] = np.nan
            test['LotArea'] = 1e9
            test['Neighborhood'] = '__unseen__'
            changed, pred = house.run_fold(x, y, tr, va, test, seed=42, threads=1)
        for key in original:
            np.testing.assert_allclose(changed[key], original[key], rtol=0, atol=1e-7)
        self.assertTrue(np.isfinite(pred).all())

    def test_published_oof(self):
        report = json.loads((ROOT / 'reports/metrics.json').read_text())
        oof = pd.read_csv(ROOT / 'reports/oof_log.csv')
        np.testing.assert_array_equal(oof.Id, self.train.Id)
        np.testing.assert_allclose(oof.log_target, np.log(self.train.SalePrice))
        for run in report['runs']:
            seed = run['seed']
            cv = KFold(report['folds'], shuffle=True, random_state=seed)
            for idx, (_, va) in enumerate(cv.split(self.train), 1):
                self.assertTrue((oof[f'fold_{seed}'].iloc[va] == idx).all())
        for key, score in report['oof_log_rmse'].items():
            actual = np.sqrt(np.mean((oof.log_target - oof[key]) ** 2))
            self.assertAlmostEqual(actual, score, places=6)
        blended = sum(oof[k] * w for k, w in report['weights'].items())
        np.testing.assert_allclose(oof.ensemble, blended, rtol=1e-6)
        legacy = pd.read_csv(ROOT / 'reports/attention_oof.csv')
        np.testing.assert_array_equal(legacy.Id, self.train.Id)
        old_report = json.loads((ROOT / 'reports/attention.json').read_text())
        self.assertAlmostEqual(house.log_rmse(oof.log_target, np.log(legacy.prediction)),
                               old_report['oof_log_rmse'], places=6)


if __name__ == '__main__':
    unittest.main()
