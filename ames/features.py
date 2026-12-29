"""Domain features for Ames housing. All rules act on one row at a time."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def exceptional(x):
    """Identify large partial sales by observed attributes only."""
    return (x["GrLivArea"].gt(4000) & x["SaleCondition"].eq("Partial")).to_numpy()


def _area(x):
    """Separate the usable indoor area and less valuable ancillary spaces."""
    living = x.GrLivArea
    basement = x.TotalBsmtSF.fillna(0)
    finished = x.BsmtFinSF1.fillna(0) + x.BsmtFinSF2.fillna(0)
    garage = x.GarageArea.fillna(0)
    porch = x[["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF"]].sum(
        axis=1
    )
    return living, basement, finished, garage, porch


def _size(x):
    living, basement, finished, garage, porch = _area(x)
    return living + 0.25 * basement + 0.35 * finished + 0.55 * garage + 0.2 * porch


def offset(x, *, detailed=False):
    """Fixed structural offsets for the tree and support vector residual models."""
    size = np.log(_size(x) / 2000)
    base = 0.65 * size
    if detailed:
        q, cond = x.OverallQual - 6, x.OverallCond - 5
        age = (x.YrSold - x.YearBuilt).clip(lower=0)
        base += 0.075 * q + 0.03 * cond - 0.002 * age.clip(upper=50)
        base += 0.095 * np.log(x.LotArea.clip(upper=20000) / 9000)
    return base.to_numpy()


def features(x):
    """One-row imputations, ordinal scores and area features shared by all regressors."""
    x = x.copy()
    x["MSSubClass"] = x.MSSubClass.astype(str)
    n = {}
    x["GarageYrBlt"] = x.GarageYrBlt.where(x.GarageYrBlt <= x.YrSold + 1, x.YearBuilt).fillna(
        x.YearBuilt
    )
    for k in (
        "GarageArea",
        "GarageCars",
        "MasVnrArea",
        "TotalBsmtSF",
        "BsmtFinSF1",
        "BsmtFinSF2",
        "BsmtUnfSF",
        "BsmtFullBath",
        "BsmtHalfBath",
    ):
        x[k] = x[k].fillna(0.0)
    x["LotFrontage"] = x.LotFrontage.fillna(np.sqrt(x.LotArea) * 0.72)
    living, basement, finished, garage, porch = _area(x)
    score = {"Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
    for k in [
        "BsmtQual",
        "BsmtCond",
        "ExterQual",
        "ExterCond",
        "HeatingQC",
        "KitchenQual",
        "FireplaceQu",
        "GarageQual",
        "GarageCond",
        "PoolQC",
    ]:
        n[k + "Score"] = x[k].map(score).fillna(0)
    for k, values in {
        "BsmtExposure": "No Mn Av Gd",
        "BsmtFinType1": "Unf LwQ Rec BLQ ALQ GLQ",
        "BsmtFinType2": "Unf LwQ Rec BLQ ALQ GLQ",
        "GarageFinish": "Unf RFn Fin",
        "Functional": "Sal Sev Maj2 Maj1 Mod Min2 Min1 Typ",
        "PavedDrive": "N P Y",
        "LotShape": "Reg IR1 IR2 IR3",
    }.items():
        n[k + "Score"] = x[k].map({v: i + 1 for i, v in enumerate(values.split())}).fillna(0)
    n["Age"] = (x.YrSold - x.YearBuilt).clip(lower=0)
    n["RemodelAge"] = (x.YrSold - x.YearRemodAdd).clip(lower=0)
    n["GarageAge"] = (x.YrSold - x.GarageYrBlt).clip(lower=0)
    n["Remodeled"] = (x.YearRemodAdd > x.YearBuilt).astype(int)
    n["New"] = (x.YearBuilt >= x.YrSold - 1).astype(int)
    n["TotalSF"] = living + basement
    n["FinishedSF"] = living + finished
    n["WeightedSF"] = _size(x)
    n["StructureSF"] = living + basement + garage + porch
    n["TotalPorch"] = porch
    n["BathsAbove"] = x.FullBath + 0.5 * x.HalfBath
    n["Baths"] = n["BathsAbove"] + x.BsmtFullBath + 0.5 * x.BsmtHalfBath
    n["FunctionalArea"] = living + 0.5 * basement
    n["YearQuality"] = x.OverallQual + x.OverallCond
    n["Condition"] = 2 * x.OverallQual + x.OverallCond
    n["QualitySum"] = (
        2 * x.OverallQual + n["ExterQualScore"] + n["KitchenQualScore"] + n["BsmtQualScore"]
    )
    for k in [
        "GarageArea",
        "2ndFlrSF",
        "TotalBsmtSF",
        "BsmtFinSF1",
        "MasVnrArea",
        "Fireplaces",
        "WoodDeckSF",
        "OpenPorchSF",
        "PoolArea",
    ]:
        n["Has" + k] = (x[k] > 0).astype(int)
    return pd.concat([x, pd.DataFrame(n, index=x.index)], axis=1)


def matrix(a, b, cat_scale=3.0):
    """Fit the SVR encoder, centers and scales on a. Only transform b."""
    numeric = a.select_dtypes(include=np.number).columns
    cat = a.columns.difference(numeric)
    o = OneHotEncoder(handle_unknown="ignore", min_frequency=3, sparse_output=False)

    def categorical(data):
        return data[cat].fillna("Missing").astype(str)

    ca = o.fit_transform(categorical(a))
    cb = o.transform(categorical(b))
    xa = a[numeric].to_numpy(dtype=np.float64)
    xb = b[numeric].to_numpy(dtype=np.float64)
    # Scale continuous columns only, leave flags at their native scale.
    mean = xa.mean(0)
    std = xa.std(0)
    unit = np.where((std < 0.5) & (np.ptp(xa, axis=0) <= 2), 1, std)
    unit[unit < 1e-8] = 1

    def transform(x, c):
        return np.column_stack([np.clip((x - mean) / unit, -4.0, 4.0), c * cat_scale])

    return transform(xa, ca), transform(xb, cb)
