"""Additive hedonic regression with a robust kernel smoother."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from .features import features


def design_frame(raw):
    """Per-row transformations. No sample averages or target inputs."""
    d = features(raw)
    d["ActualMonth"] = (d.YrSold - 2006) * 12 + d.MoSold
    d["NearRail"] = d.Condition1.str.startswith("RR").astype(int)
    d["UpperQuality"] = (d.OverallQual - 7).clip(lower=0)
    a = d.Age
    size = np.log(d.WeightedSF / 2000)
    lot = np.log(d.LotArea.clip(lower=1000) / 9000)
    q = d.OverallQual - 6
    c = d.OverallCond - 5
    above = np.log(d.GrLivArea / 1400)
    finished = d.BsmtFinSF1 + d.BsmtFinSF2
    in_unit = d.BldgType.isin(["Twnhs", "TwnhsE", "Duplex"]).astype(float)
    age = np.minimum(60, a) / 50
    exposed = np.maximum(0, d.BsmtExposureScore - 1)
    d["slope"] = np.minimum(2, lot) * (1 - 0.7 * in_unit)
    d["size"] = size
    d["ground"] = np.log(d["1stFlrSF"] / 1000)
    d["exposed"] = exposed
    d["logage"] = np.log1p(a / 8)
    d["front"] = np.log(d.LotFrontage.clip(lower=25, upper=120) / 70)
    d["finishratio"] = finished / d.WeightedSF
    d["bsratio"] = d.TotalBsmtSF / d.WeightedSF
    d["garageratio"] = d.GarageArea / d.WeightedSF
    d["porch"] = np.log1p(d.TotalPorch / 150)
    d["firstfraction"] = d["1stFlrSF"] / d.GrLivArea
    d["buildingage"] = age
    d["q"] = q
    d["c"] = c
    d["excellence"] = np.maximum(0, q - 1)
    d["badcond"] = np.minimum(0, c)
    d["liv"] = above
    d["remodel"] = d.RemodelAge / 40
    d["normal"] = d.SaleCondition.eq("Normal").astype(int)
    d["lowquality"] = np.minimum(q, -1)
    d["unit"] = in_unit
    d["age2"] = ((d.YearBuilt - 1970) / 50).clip(lower=-1.6, upper=1)
    d["finishedquality"] = (d.BsmtFinType1Score - 2) * d.finishratio
    d["service"] = np.maximum(0, 8 - d.FunctionalScore)
    d["wood"] = np.sqrt(d.WoodDeckSF)
    d["screen"] = np.sqrt(d.ScreenPorch)
    d["business"] = d.MSZoning.eq("C (all)").astype(int)
    d["is_sale"] = d.SaleCondition.eq("Abnorml").astype(int)
    d["good"] = d.Condition1.isin(["PosN", "PosA"]).astype(int)
    d["adjacent"] = d.Condition1.isin(["Artery", "Feedr"]).astype(int)
    d["closed"] = d.CentralAir.eq("N").astype(int)
    d["brick"] = np.log1p(d.MasVnrArea / 100)
    d["era"] = np.floor(np.minimum(d.YearBuilt, 2009) / 10).astype(str)
    d["recent"] = (d.RemodelAge < 3).astype(int)
    return d


def prior(d):
    """Fixed prior mean in natural log dollars before fitting residuals."""
    return (
        12.01
        + 0.64 * d["size"]
        + 0.10 * d.slope
        + 0.064 * d.q
        + 0.035 * d.c
        - 0.12 * d.buildingage
        + 0.026 * d.excellence
        + 0.035 * d.badcond
        - 0.026 * d.service
        - 0.045 * d.is_sale
        + 0.010 * d.exposed
        - 0.045 * d.closed
        - 0.04 * d.adjacent
        + 0.018 * d.good
        - 0.026 * d.remodel
    ).values


def columns(d, scale):
    z = d[list(scale)].to_numpy(dtype=float)
    return z * np.array(list(scale.values()))


def linear(d):
    # Per-unit variation around the offset in log-price units.
    scale = {
        "q": 0.065,
        "c": 0.042,
        "excellence": 0.038,
        "badcond": 0.04,
        "lowquality": 0.03,
        "slope": 0.09,
        "size": 0.21,
        "liv": 0.14,
        "bsratio": 0.08,
        "garageratio": 0.16,
        "finishratio": 0.12,
        "finishedquality": 0.03,
        "front": 0.03,
        "porch": 0.035,
        "ground": 0.07,
        "firstfraction": 0.08,
        "Age": 0.001,
        "buildingage": 0.065,
        "age2": 0.045,
        "logage": 0.026,
        "remodel": 0.04,
        "New": 0.035,
        "recent": 0.02,
        "Remodeled": 0.022,
        "GarageAge": 0.0005,
        "unit": 0.06,
        "good": 0.04,
        "adjacent": 0.03,
        "NearRail": 0.03,
        "business": 0.12,
        "GarageArea": 0.00007,
        "GrLivArea": 0.000035,
        "TotalBsmtSF": 0.000025,
        "BsmtFinSF1": 0.00004,
        "GarageCars": 0.025,
        "Baths": 0.024,
        "BathsAbove": 0.022,
        "HasGarageArea": 0.035,
        "HasTotalBsmtSF": 0.035,
        "Has2ndFlrSF": 0.035,
        "HasFireplaces": 0.023,
        "KitchenAbvGr": 0.025,
        "BedroomAbvGr": 0.02,
        "TotRmsAbvGrd": 0.012,
        "Fireplaces": 0.017,
        "exposed": 0.017,
        "GarageFinishScore": 0.012,
        "FunctionalScore": 0.021,
        "brick": 0.012,
        "wood": 0.001,
        "screen": 0.0016,
        "OpenPorchSF": 0.00009,
        "EnclosedPorch": 0.00011,
        "BsmtQualScore": 0.018,
        "HeatingQCScore": 0.015,
        "KitchenQualScore": 0.023,
        "ExterQualScore": 0.024,
        "ExterCondScore": 0.018,
        "PavedDriveScore": 0.02,
        "FireplaceQuScore": 0.007,
        "GarageQualScore": 0.012,
        "GarageCondScore": 0.01,
        "YrSold": 0.012,
        "MoSold": 0.0015,
        "closed": 0.022,
    }
    return columns(d, scale)


def categories():
    scale = {
        "Neighborhood": 0.065,
        "SaleCondition": 0.045,
        "SaleType": 0.027,
        "MSSubClass": 0.032,
        "MSZoning": 0.05,
        "BldgType": 0.046,
        "HouseStyle": 0.022,
        "Condition1": 0.026,
        "LotConfig": 0.012,
        "LotShape": 0.012,
        "LandContour": 0.019,
        "LandSlope": 0.023,
        "Exterior1st": 0.012,
        "Exterior2nd": 0.01,
        "RoofStyle": 0.015,
        "MasVnrType": 0.012,
        "Foundation": 0.018,
        "Functional": 0.035,
        "CentralAir": 0.014,
        "HeatingQC": 0.013,
        "BsmtQual": 0.018,
        "BsmtExposure": 0.014,
        "BsmtFinType1": 0.015,
        "BsmtFinType2": 0.01,
        "ExterQual": 0.019,
        "ExterCond": 0.013,
        "FireplaceQu": 0.01,
        "KitchenQual": 0.023,
        "Fence": 0.011,
        "PavedDrive": 0.018,
        "GarageType": 0.027,
        "GarageFinish": 0.015,
        "GarageQual": 0.013,
        "GarageCond": 0.013,
        "YrSold": 0.016,
        "MoSold": 0.009,
        "era": 0.017,
        "OverallQual": 0.021,
        "OverallCond": 0.016,
        "Alley": 0.017,
    }
    return scale


def smooth_design(d):
    dims = [
        ({"q": 0.56, "c": 0.45, "size": 1.4, "age2": 0.6}, 0.05),
        ({"q": 0.5, "size": 1.25, "slope": 1.0, "liv": 0.9, "ground": 0.6}, 0.045),
        ({"Age": 0.039, "RemodelAge": 0.04, "c": 0.42}, 0.032),
        ({"GarageArea": 0.002, "GarageCars": 0.43, "HasGarageArea": 0.45}, 0.02),
        ({"slope": 1.0, "unit": 0.9, "front": 1.5}, 0.03),
        ({"TotalBsmtSF": 0.00075, "finishratio": 3, "BsmtFinType1Score": 0.22}, 0.024),
        ({"KitchenQualScore": 0.45, "ExterQualScore": 0.5, "q": 0.45}, 0.036),
        ({"q": 0.45, "c": 0.5, "buildingage": 1.0, "FunctionalScore": 0.35}, 0.04),
        ({"liv": 1.6, "BedroomAbvGr": 0.4, "Baths": 0.35, "firstfraction": 1.0}, 0.026),
        ({"ActualMonth": 0.13}, 0.014),
    ]
    return [(columns(d, scale), weight) for scale, weight in dims]


def make_kernel(d, n, local, cat_scale=1.0, nonlinear=1.0, linear_scale=1.0):
    """First n rows train, remaining rows predict. Build only train-referenced blocks."""
    z = linear(d)
    z -= z[:n].mean(axis=0)
    k = 0.15**2 + (z @ z[:n].T) * linear_scale**2
    for c, s in categories().items():
        codes = pd.factorize(d[c])[0]
        block = codes[:, None] == codes[:n][None, :]
        k += block * (s * cat_scale) ** 2
        if c == "Neighborhood" and local:
            loc = columns(d, {"q": 0.4, "size": 1.3, "age2": 0.7, "unit": 0.6})
            k += block * (local * 0.05) ** 2 * np.exp(-0.5 * cdist(loc, loc[:n], "sqeuclidean"))
    if nonlinear:
        for a, weight in smooth_design(d):
            k += (nonlinear * weight) ** 2 * np.exp(-0.5 * cdist(a, a[:n], "sqeuclidean"))
    return k


def noise(x):
    """Prior observation standard deviations in log-price units."""
    sig = (
        0.077
        + 0.019 * (-x.q).clip(lower=0)
        + 0.015 * (-x.c).clip(lower=0)
        + 0.013 * x.service
        + 0.043 * x.business
        + 0.012 * (x.q > 2).astype(int)
        + 0.058 * x.is_sale
        + 0.085 * x.SaleCondition.isin(["Alloca", "Family"]).astype(int)
        + 0.014 * (x.SaleCondition == "Partial").astype(int)
    )
    return sig.to_numpy()


def smooth(
    d,
    y,
    noise_weight=0.65,
    local=1.0,
    cat_scale=1.0,
    nonlinear=1.0,
    linear_scale=1.0,
    alpha=1.0,
    delta=2.2,
):
    n = len(y)
    mean = prior(d)
    r = y - mean[:n]
    k = make_kernel(d, n, local, cat_scale, nonlinear, linear_scale)
    sigma = (noise_weight * noise(d.iloc[:n]) + (1 - noise_weight) * 0.09) * alpha
    return _robust_predict(k, r, mean[n:], sigma, delta)


def _robust_predict(k, r, offset, sigma, delta):
    """Iteratively downweight large training residuals by increasing their variance."""
    n = len(r)
    var = sigma**2
    eye = np.diag_indices(n)
    if not np.isfinite(k).all() or not np.isfinite(r).all() or not np.isfinite(sigma).all():
        raise ValueError("Non-finite kernel inputs. Check the housing features.")
    for _ in range(4):
        mat = k[:n].copy()
        mat[eye] += var
        w = solve(mat, r, assume_a="pos", check_finite=False)
        errors = var * w
        var = sigma**2 * np.maximum(1.0, np.abs(errors) / (sigma * delta))
    return offset + k[n:] @ w


def extra(d):
    d = d.copy()
    d["log_lot"] = np.log(d.LotArea.clip(lower=1500, upper=50000) / 9000)
    d["log_garage"] = np.log1p(d.GarageArea / 200)
    d["amenities"] = np.log1p((d.WoodDeckSF + d.ScreenPorch + d.OpenPorchSF) / 100)
    d["frontage"] = (d.LotFrontage / np.sqrt(d.LotArea)).clip(upper=1.4)
    d["garage_recent"] = (d.GarageYrBlt > d.YearBuilt + 3).astype(float)
    d["old_era"] = ((d.YearBuilt - 1935) / 30).clip(lower=-1.0, upper=0.0)
    d["luxury"] = (d.OverallQual >= 9).astype(float)
    d["crisis"] = (d.YrSold > 2008).astype(float)
    d["distress"] = 1.0 - d["normal"] - d.SaleCondition.eq("Partial").astype(float)
    d["q_cond"] = d["q"] * d["c"]
    d["no_renewal"] = (d.Age == d.RemodelAge).astype(float)
    d["hood_type"] = d.Neighborhood.astype(str) + "-" + d.BldgType.astype(str)
    d["area_soil"] = d["log_lot"] * d["q"]
    d["solar"] = np.sin(2 * np.pi * d.MoSold / 12)
    d["cosmo"] = np.cos(2 * np.pi * d.MoSold / 12)
    d["fireplace"] = (d.Fireplaces > 0).astype(float) * d.FireplaceQuScore
    d["bsmt_live"] = (d.BsmtFinType1Score >= 4).astype(float) * d.BsmtFinSF1
    d["baths_first"] = d.FullBath + d.HalfBath / 2
    d["bath_load"] = d.Baths / (d.GrLivArea / 1000).clip(lower=0.45)
    d["vintage"] = np.floor(d.YearBuilt / 5)
    return d


def geo_kernel(
    d,
    n,
    loc_scale=1.0,
    length=1.0,
    comparable=1.0,
    geography=1.0,
    neighbor=1.0,
    penalties=1.0,
    extra_kernel=True,
):
    """Add distance and neighborhood kernels to structural similarities."""
    z = linear(d)
    z -= z[:n].mean(axis=0)
    k = 0.15**2 + (z @ z[:n].T) * 0.85**2
    if extra_kernel:
        scale = {
            "amenities": 0.017,
            "frontage": 0.024,
            "garage_recent": 0.02,
            "old_era": 0.032,
            "luxury": 0.028,
            "distress": 0.028,
            "q_cond": 0.007,
            "no_renewal": 0.017,
            "area_soil": 0.012,
            "fireplace": 0.006,
            "bsmt_live": 0.000035,
            "baths_first": 0.018,
            "bath_load": 0.02,
            "log_lot": 0.044,
            "log_garage": 0.025,
            "solar": 0.012,
            "cosmo": 0.012,
        }
        z = columns(d, scale)
        z -= z[:n].mean(axis=0)
        k += z @ z[:n].T
    cat = categories()
    cat.update(hood_type=0.023, vintage=0.011)
    for name, w in cat.items():
        code = pd.factorize(d[name])[0]
        same = code[:, None] == code[:n][None, :]
        if name in ("Neighborhood", "hood_type"):
            s = neighbor
        elif name in ("SaleCondition", "MSZoning", "SaleType", "Functional"):
            s = penalties
        else:
            s = 0.75
        k += same * (s * w) ** 2

    def gaussian(a):
        return np.exp(-0.5 * cdist(a, a[:n], "sqeuclidean"))

    for z, w in smooth_design(d):
        k += gaussian(z) * w**2
    z = columns(
        d, dict(q=0.4, c=0.4, FunctionalScore=0.45, distress=1.0, business=1.0, age2=0.6, unit=0.8)
    )
    k += 0.042**2 * gaussian(z)
    z = columns(
        d,
        dict(
            q=0.28,
            c=0.27,
            slope=0.62,
            size=1.0,
            Age=0.012,
            remodel=0.6,
            FunctionalScore=0.32,
            unit=1.0,
            bsratio=1.8,
            firstfraction=1.2,
            finishratio=1.6,
            log_garage=0.6,
        ),
    )
    k += 0.048**2 * gaussian(z)
    # Approximate east-west and north-south distances in km near Ames.
    xy = columns(d, dict(Longitude=82.7, Latitude=111.1))
    dist = cdist(xy, xy[:n])
    locdist = dist / max(length, 0.01)
    hood = pd.factorize(d.Neighborhood)[0]
    hood = hood[:, None] == hood[:n][None, :]
    similar = gaussian(columns(d, dict(q=0.4, size=1.4, age2=0.7, unit=0.8)))
    k += (neighbor * 0.045) ** 2 * hood * similar
    if loc_scale:
        fine = np.exp(-locdist / 0.18)
        medium = np.exp(-locdist / 0.64)
        far = np.exp(-locdist / 2.0)
        k += loc_scale**2 * (
            (0.050**2 * fine + 0.04**2 * medium + 0.032**2 * far) * geography**2
            + 0.049**2 * medium * similar
        )
    if comparable:
        sub = columns(
            d,
            dict(
                age2=5.0,
                q=0.4,
                c=0.35,
                GrLivArea=0.004,
                TotalBsmtSF=0.0025,
                GarageArea=0.003,
                firstfraction=3.0,
                unit=1.7,
            ),
        )
        k += comparable**2 * (0.036**2 * gaussian(sub) * np.exp(-dist / 0.55))
    return k


def fit_geo(d, y, alpha=1.0, delta=1.85, ambiguity=0.85, bias=1.0, **opts):
    d = extra(d)
    n = len(y)
    mean = (
        prior(d)
        + bias
        * (
            -0.125 * d.business
            - 0.02 * d.distress
            - 0.012 * d.crisis
            - 0.02 * d.UpperQuality.clip(upper=1)
            + 0.035 * d.luxury
            + 0.005 * d.service
        ).values
    )
    r = y - mean[:n]
    k = geo_kernel(d, n, **opts)
    sig = (0.09 + ambiguity * (noise(d.iloc[:n]) - 0.09)) * alpha
    return _robust_predict(k, r, mean[n:], sig, delta)
