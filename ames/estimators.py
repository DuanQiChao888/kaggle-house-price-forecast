"""Two fixed CPU ensembles. All learned transformations fit only on the training fold."""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVR

from .features import exceptional, features, matrix, offset
from .kernels import design_frame, fit_geo, smooth
from .locations import locations

WEIGHTS = {
    "hedonic": {"hedonic": 0.35, "local": 0.25, "boost": 0.25, "svr": 0.15},
    "spatial": {"local": 0.35, "district": 0.30, "boost": 0.20, "svr": 0.15},
}


def spatial(d, coords):
    f = features(d)
    f[["lon", "lat"]] = coords
    f["lon"] = (f.lon + 93.63) * 82.7
    f["lat"] = (f.lat - 42.03) * 111.1
    f["logArea"] = np.log(f.LotArea)
    f["logSize"] = np.log(f.WeightedSF)
    f["logAge"] = np.log1p(f.Age)
    f["distress"] = 1 - f.SaleCondition.isin(["Normal", "Partial"]).astype(int)
    f["FirstFraction"] = f["1stFlrSF"] / f.GrLivArea
    return f


TREE_FEATURES = """
MSSubClass MSZoning LotArea LotFrontage Neighborhood Condition1
BldgType OverallCond OverallQual YearBuilt YearRemodAdd ExterQualScore
ExterCondScore BsmtQualScore BsmtExposureScore BsmtFinType1Score BsmtFinSF1 TotalBsmtSF
HeatingQCScore CentralAir 1stFlrSF 2ndFlrSF GrLivArea KitchenQualScore
FunctionalScore Fireplaces GarageType GarageArea GarageCars TotalPorch
ScreenPorch SaleCondition SaleType Age RemodelAge Baths
WeightedSF FinishedSF YrSold lon lat KitchenAbvGr
BedroomAbvGr TotRmsAbvGrd Exterior1st MoSold MasVnrArea HouseStyle
WoodDeckSF OpenPorchSF GarageFinishScore GarageYrBlt PavedDrive FireplaceQuScore
LotShape Foundation LandContour GarageQualScore HasFireplaces Has2ndFlrSF
HasTotalBsmtSF distress FirstFraction BsmtFullBath BsmtUnfSF BsmtFinSF2
GarageCondScore BsmtCondScore Functional
""".split()


def _boost(a, b, target, seed, spatial_model):
    cats = a.select_dtypes(exclude=np.number).columns
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore", min_frequency=3)
    xa = np.column_stack([a.drop(columns=cats), enc.fit_transform(a[cats].fillna("Missing"))])
    xb = np.column_stack([b.drop(columns=cats), enc.transform(b[cats].fillna("Missing"))])
    model = CatBoostRegressor(
        depth=5,
        random_seed=seed,
        iterations=1250 if spatial_model else 1450,
        learning_rate=0.034 if spatial_model else 0.035,
        loss_function="Huber:delta=0.16" if spatial_model else "RMSE",
        l2_leaf_reg=3,
        random_strength=0.9 if spatial_model else 1.0,
        border_count=128,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
    )
    center = target.mean() if spatial_model else 0.0
    model.fit(xa, target - center)
    return model.predict(xb, thread_count=1) + center


def _regular_sales(a, t, b, seed, lookup):
    """Produce log-price components for houses outside the large partial-sale group."""
    predictions = {}
    if lookup is None:
        pa, pb = features(a), features(b)
        gp = pd.concat([design_frame(a), design_frame(b)], ignore_index=True)
        predictions["hedonic"] = smooth(gp, t, alpha=1.1, cat_scale=0.63, linear_scale=0.85)
        predictions["local"] = smooth(gp, t, nonlinear=1.4, local=1.5, alpha=0.78)
        xa, xb = matrix(pa, pb)
        svm = SVR(C=4.0, epsilon=0.008, gamma=0.00035)
        predictions["svr"] = svm.fit(xa, t - offset(a, detailed=True)).predict(xb) + offset(
            b, detailed=True
        )
        predictions["boost"] = _boost(pa, pb, t - offset(a), seed, False) + offset(b)
    else:
        combined = pd.concat([a, b], ignore_index=True)
        coords = locations(combined, lookup)
        d = design_frame(combined)
        d[["Longitude", "Latitude"]] = coords
        predictions["local"] = fit_geo(
            d, t, neighbor=0.85, loc_scale=0.8, extra_kernel=False, penalties=0.65
        )
        predictions["district"] = fit_geo(d, t, length=1.5, loc_scale=0.75)
        pa = spatial(a, coords.iloc[: len(a)].set_axis(a.index))
        pb = spatial(b, coords.iloc[len(a) :].set_axis(b.index))
        target = t - offset(a)
        shift = offset(b)
        predictions["boost"] = (
            _boost(pa[TREE_FEATURES], pb[TREE_FEATURES], target, seed, True) + shift
        )
        xa, xb = matrix(pa, pb)
        svm = SVR(C=5.0, epsilon=0.012, gamma=0.00035)
        predictions["svr"] = svm.fit(xa, target - target.mean()).predict(xb) + target.mean() + shift
    return predictions


def adapt_mix(q, components):
    """Shift weight to the two kernel estimates on low-quality or commercial properties.

    The gate uses only observed features. Its range [-0.15, 1] keeps all four
    resulting weights non-negative, and the local:district ratio stays at 7:6.
    """
    quality = np.clip((6 - q.OverallQual.to_numpy()) / 3, 0, 1)
    condition = np.clip((5 - q.OverallCond.to_numpy()) / 2, 0, 1)
    commercial = q.MSZoning.eq("C (all)").to_numpy()
    risk = np.maximum(quality, condition)
    shift = np.where(commercial, 1.0, risk)
    shift -= 0.15 * (~commercial & (q.OverallQual.to_numpy() > 4) & (q.OverallCond.to_numpy() > 4))
    kernels = (7 * components.local.to_numpy() + 6 * components.district.to_numpy()) / 13
    fixed = components.ensemble.to_numpy()
    return fixed + shift * (kernels - fixed)


def predict_log(x, y, q, seed, lookup=None):
    """Fit on x and log targets y, predict in q order. Pass lookup for the spatial model."""
    if {"Id", "SalePrice"}.intersection(x) or not x.columns.equals(q.columns):
        raise ValueError("Use aligned feature frames with no Id or SalePrice columns")
    y = np.asarray(y, dtype=float)
    if y.shape != (len(x),) or not len(x) or not np.isfinite(y).all():
        raise ValueError("Supply one finite log price for each training row")
    weights = WEIGHTS["hedonic" if lookup is None else "spatial"]
    rare = exceptional(x)
    unusual = exceptional(q)
    # Complete the hierarchy using training observations only, even if both unusual
    # transactions happen to be in the same validation fold.
    group = rare if rare.any() else x.SaleCondition.eq("Partial").to_numpy()
    reference = y[group].mean() if group.any() else y.mean()
    result = pd.DataFrame(reference, index=np.arange(len(q)), columns=list(weights))
    if (~unusual).any():
        if rare.all():
            raise ValueError("Need at least one ordinary training sale")
        predictions = _regular_sales(x[~rare], y[~rare], q[~unusual], seed, lookup)
        for name, p in predictions.items():
            result.loc[~unusual, name] = p
    result["ensemble"] = sum(result[k] * v for k, v in weights.items())
    if lookup is not None:
        result["adaptive"] = adapt_mix(q, result)
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite prediction")
    return result
