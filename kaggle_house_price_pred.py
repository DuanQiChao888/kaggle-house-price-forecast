"""Train and evaluate a leakage-safe House Prices ensemble on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor


DATA_DIR = Path(__file__).resolve().parent / '01_Data' / '02_DataSet_Kaggle_House'
WEIGHTS = {'elastic_net': 0.125, 'svr': 0.125, 'xgboost': 0.75}
TARGET = 'SalePrice'


def load_data(root):
    root = Path(root)
    for directory, prefix in [(root, 'kaggle_house_pred_'), (root, ''),
                              (root / 'kaggle_house_pred', '')]:
        files = [directory / f'{prefix}{kind}.csv' for kind in ('train', 'test')]
        if all(f.is_file() for f in files):
            train, test = [pd.read_csv(f) for f in files]
            break
    else:
        raise FileNotFoundError(f'No matching train/test CSV pair in {root}')
    for frame in (train, test):
        if frame.empty or 'Id' not in frame or frame.Id.isna().any() or not frame.Id.is_unique:
            raise ValueError('Ids must be nonempty, nonmissing and unique in each CSV')
    if TARGET not in train or TARGET in test or set(train) - {TARGET} != set(test):
        raise ValueError('Feature columns must agree and only training may contain SalePrice')
    if not np.isfinite(train[TARGET]).all() or (train[TARGET] <= 0).any():
        raise ValueError('SalePrice must be finite and positive')
    return train, test


def engineer(x):
    """Deterministic per-house features. No column statistics are used here."""
    x = x.copy()
    x['MSSubClass'] = x.MSSubClass.astype(str)
    x['MoSold'] = x.MoSold.astype(str)
    for key in ('BsmtQual', 'GarageQual', 'FireplaceQu', 'KitchenQual', 'ExterQual',
                'HeatingQC', 'ExterCond', 'GarageCond', 'BsmtCond'):
        quality = {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5}
        x[key + 'Score'] = x[key].map(quality).fillna(0)
    x['Age'] = (x.YrSold - x.YearBuilt).clip(lower=0)
    x['RemodelAge'] = (x.YrSold - x.YearRemodAdd).clip(lower=0)
    x['Remodeled'] = (x.YearBuilt != x.YearRemodAdd).astype(int)
    x['TotalSF'] = x.GrLivArea + x.TotalBsmtSF.fillna(0)
    x['FinishedSF'] = x.GrLivArea + x.BsmtFinSF1.fillna(0) + x.BsmtFinSF2.fillna(0)
    x['PorchSF'] = x[['OpenPorchSF', 'EnclosedPorch', '3SsnPorch', 'ScreenPorch',
                      'WoodDeckSF']].sum(axis=1)
    x['Baths'] = (x.FullBath + x.BsmtFullBath.fillna(0)
                  + 0.5 * (x.HalfBath + x.BsmtHalfBath.fillna(0)))
    for key in ('GarageArea', 'TotalBsmtSF', '2ndFlrSF', 'PoolArea', 'Fireplaces'):
        x['Has' + key] = (x[key] > 0).astype(int)
    for key in ('LotFrontage', 'LotArea', 'GrLivArea', 'TotalSF', 'FinishedSF', 'Age',
                'RemodelAge', '1stFlrSF', 'MiscVal', 'LowQualFinSF', 'PoolArea'):
        x[key] = np.log1p(x[key])
    return x


def preprocessor():
    numeric = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                            StandardScaler())
    categories = make_pipeline(
        SimpleImputer(strategy='constant', fill_value='__missing__'),
        OneHotEncoder(handle_unknown='ignore', min_frequency=4, sparse_output=False),
    )
    return ColumnTransformer([
        ('numeric', numeric, make_column_selector(dtype_include=np.number)),
        ('categorical', categories, make_column_selector(dtype_exclude=np.number)),
    ])


def models(seed, threads):
    return {
        'elastic_net': ElasticNet(alpha=0.0005, l1_ratio=0.9, max_iter=30000),
        'svr': SVR(C=15, gamma=0.0006, epsilon=0.012),
        'xgboost': XGBRegressor(
            objective='reg:squarederror', tree_method='hist', max_depth=3,
            learning_rate=0.028, n_estimators=1250, min_child_weight=2,
            colsample_bytree=0.7, subsample=0.75, reg_lambda=1.0,
            random_state=seed, n_jobs=threads,
        ),
    }


def run_fold(x, y, tr, va, test, seed, threads, clip=True):
    """Hold the validation fold and test set out of every fit, including encoding."""
    y_fit = y[tr]
    preds = {}
    baseline = make_pipeline(preprocessor(), Ridge(alpha=20, solver='cholesky'))
    preds['ridge'] = baseline.fit(x.iloc[tr], y_fit).predict(x.iloc[va])
    preds['geometric_mean'] = np.full(len(va), y_fit.mean())
    frames = [engineer(part) for part in (x.iloc[tr], x.iloc[va], test)]

    def encode(parts):
        prep = preprocessor()
        return prep.fit_transform(parts[0]), prep.transform(parts[1]), prep.transform(parts[2])

    # Trees already extrapolate in steps. Keep their original feature ranges.
    raw_features = encode(frames)
    robust_features = raw_features
    if clip:
        source = frames[0]
        levels = source.select_dtypes(include=np.number).nunique()
        continuous = levels.index[levels > 20]
        limits = source[continuous].quantile([0.005, 0.995])
        for part in frames:
            part[continuous] = part[continuous].clip(limits.iloc[0], limits.iloc[1], axis=1)
        robust_features = encode(frames)
    test_log = np.zeros(len(test))
    preds['ensemble'] = np.zeros(len(va))
    for name, model in models(seed, threads).items():
        tx, vx, sx = raw_features if name == 'xgboost' else robust_features
        model.fit(tx, y_fit)
        preds[name] = model.predict(vx)
        preds['ensemble'] += WEIGHTS[name] * preds[name]
        test_log += WEIGHTS[name] * model.predict(sx)
    return preds, test_log


def log_rmse(log_true, log_pred):
    return float(np.sqrt(np.mean((np.asarray(log_true) - np.asarray(log_pred)) ** 2)))


def cross_validate(train, test, folds, seed, threads, clip):
    x = train.drop(columns=['Id', TARGET])
    y = np.log(train[TARGET].to_numpy(dtype=float))
    out = pd.DataFrame({'Id': train.Id.to_numpy(), 'fold': -1, 'log_target': y})
    test_log = np.zeros(len(test))
    scores = []
    cv = KFold(n_splits=folds, shuffle=True, random_state=seed)
    for index, (tr, va) in enumerate(cv.split(x)):
        pred, split_test = run_fold(x, y, tr, va, test[x.columns], seed + index, threads, clip)
        test_log += split_test / folds
        out.loc[va, 'fold'] = index + 1
        for name, values in pred.items():
            out.loc[va, name] = values
        metrics = {k: log_rmse(y[va], p) for k, p in pred.items()}
        scores.append(metrics)
        print(f'Fold {index + 1}/{folds}  Ridge {metrics["ridge"]:.6f}  '
              f'ensemble {metrics["ensemble"]:.6f}', flush=True)
    if (out.fold < 1).any() or not np.isfinite(out.iloc[:, 2:]).all().all():
        raise ValueError('OOF predictions are incomplete or nonfinite')
    overall = {name: log_rmse(y, out[name].to_numpy()) for name in scores[0]}

    return out, test_log, {'seed': seed, 'oof_log_rmse': overall, 'fold_log_rmse': scores}


def train_predict(train, test, folds, seeds, threads, clip=True):
    """Average validation predictions by row, never across nonmatching folds."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Provide at least one unique seed, without duplicates')
    out = pd.DataFrame({'Id': train.Id.to_numpy(), 'log_target': np.log(train[TARGET].to_numpy())})
    test_log = np.zeros(len(test))
    runs = []
    for seed in seeds:
        print('Random seed:', seed)
        frame, pred, summary = cross_validate(train, test, folds, seed, threads, clip)
        runs.append(summary)
        test_log += pred / len(seeds)
        out[f'fold_{seed}'] = frame.fold
        for key in summary['oof_log_rmse']:
            out[key] = out.get(key, 0.) + frame[key] / len(seeds)
    overall = {key: log_rmse(out.log_target, out[key]) for key in runs[0]['oof_log_rmse']}
    summary = {
        'folds': folds, 'weights': WEIGHTS, 'threads': threads, 'clip': clip,
        'train_rows': len(train), 'test_rows': len(test),
        'oof_log_rmse': overall, 'runs': runs,
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__,
                     'sklearn': sklearn.__version__, 'xgboost': xgboost.__version__},
    }
    submission = pd.DataFrame({'Id': test.Id.to_numpy(), TARGET: np.exp(test_log).round(2)})
    validate_submission(submission, test)
    return summary, out, submission


def validate_submission(submission, test):
    if list(submission) != ['Id', TARGET] or not np.array_equal(submission.Id, test.Id):
        raise ValueError('Submission schema or Id order mismatch')
    prices = submission[TARGET]
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError('Every prediction must be finite and positive')
    if len(prices) > 1 and prices.nunique() == 1:
        raise ValueError('Model produced constant predictions; refusing to export')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--seeds', '--seed', type=int, nargs='+', default=[42, 2026])
    parser.add_argument('--no-clip', action='store_true', help='Disable fold-local clipping for ElasticNet and SVR')
    parser.add_argument('--threads', type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    train, test = load_data(args.data_dir)
    with threadpool_limits(limits=args.threads):
        summary, out, submission = train_predict(train, test, args.folds, args.seeds, args.threads,
                                                  clip=not args.no_clip)
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'metrics.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    out.to_csv(dest / 'oof_log.csv', index=False)
    submission.to_csv(dest / 'submission.csv', index=False, float_format='%.2f')
    print('OOF log RMSE:', summary['oof_log_rmse'])
    print(f'Wrote {len(submission)} predictions to {dest / "submission.csv"}')


if __name__ == '__main__':
    main()
