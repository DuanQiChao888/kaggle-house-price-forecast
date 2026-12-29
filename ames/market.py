"""Market dynamics and comparable sales, on natural log prices.

Every row of d is a feature vector. The first n rows are training observations.
Only the first n rows have a price. The trailing rows are queries.
"""

import numpy as np
import pandas as pd

from .context import housing_kernel
from .estimators import WEIGHTS, adapt_mix, predict_log
from .features import exceptional
from .kernels import _robust_predict, design_frame, extra, geo_kernel, noise, prior
from .locations import locations
from .weighting import sale_parameters

VARIANTS = ("context", "prior_only", "weights_only", "weighted")


def time_kernel(d, n):
    """Estimate shared changes in the price of similar homes over time."""

    def gap(c):
        a = d[c].to_numpy()
        return np.abs(a[:, None] - a[None, :n])

    def different(c):
        a = d[c].fillna("unknown").to_numpy()
        return a[:, None] != a[None, :n]

    def pair(x):
        v = np.asarray(x, dtype=float)
        return v[:, None] * v[None, :n]

    quality = (
        0.5 * gap("OverallQual")
        + 0.26 * gap("OverallCond")
        + 0.37 * gap("FunctionalScore")
        + 0.22 * gap("ExterQualScore")
    )
    transaction = (
        0.72 * different("SaleCondition")
        + 0.49 * different("SaleType")
        + 0.28 * different("MSZoning")
    )
    similarity = np.exp(
        -0.25 * quality
        - 0.014 * gap("YearBuilt")
        - 0.5 * gap("size")
        - 0.64 * transaction
        - 0.65 * gap("unit")
    )
    time = np.exp(-0.08 * gap("ActualMonth"))
    # Each property segment gets its own slope and its own shift in the last two years.
    trend = pair((d.YrSold - 2008) / 2.0)
    late = pair(d.YrSold.ge(2009).astype(float) - 0.4)
    segments = (
        pair(d.q / 2.0)
        + pair(d.Age > 50)
        + pair(d.Age < 3)
        + pair(d.OverallQual.ge(7).astype(float) - 0.5)
        + pair(d.distress)
    )
    return 0.027**2 * similarity * time + 0.033**2 * (0.7 * late + 0.3 * trend) * segments


def comparable_prices(d, y, mean):
    """Transfer deviations from structural value between houses of similar design."""
    n = len(y)

    def gap(c):
        a = d[c].to_numpy()
        return np.abs(a[n:, None] - a[:n])

    def different(c):
        a = d[c].fillna("unknown").to_numpy()
        return a[n:, None] != a[:n]

    shape = (
        0.63 * gap("OverallQual")
        + 0.47 * gap("OverallCond")
        + 0.025 * gap("YearBuilt")
        + 3 * gap("size")
    )
    categories = (
        0.7 * different("BldgType")
        + 0.4 * different("MSSubClass")
        + 0.7 * different("SaleCondition")
        + 1.0 * different("MSZoning")
    )
    distance = (
        shape
        + 1.12 * categories
        + 3 * gap("ground")
        + 0.045 * gap("Age")
        + 0.02 * gap("YearRemodAdd")
        + 0.004 * gap("GarageArea")
        + 0.003 * gap("TotalBsmtSF")
    )
    # Restrict influence when the training fold has few good comparables.
    support = np.minimum(1.0, np.exp(-0.5 * distance**2).sum(axis=1) / 4.0)
    w = np.exp(-(distance - distance.min(axis=1, keepdims=True))) / noise(d.iloc[:n])[None, :] ** 2
    w /= w.sum(1, keepdims=True)
    residual = y - mean[:n]
    deviations = np.abs(residual[None, :] - (w @ residual)[:, None])
    robust = w * np.minimum(1.0, 0.125 / np.maximum(0.001, deviations))
    robust /= robust.sum(1, keepdims=True)
    return mean[n:] + robust @ residual, support


def _estimates(d, y, variants):
    """Return the time-aware estimate and the comparable-sales adjustment."""
    d = extra(d)
    n = len(y)
    mean = (
        prior(d)
        + (
            -0.125 * d.business
            - 0.02 * d.distress
            - 0.012 * d.crisis
            - 0.02 * d.UpperQuality.clip(upper=1)
            + 0.035 * d.luxury
            + 0.005 * d.service
        ).values
    )
    loc = geo_kernel(d, n, neighbor=0.85, loc_scale=0.8, extra_kernel=False, penalties=0.65)
    far = geo_kernel(d, n, length=1.5, loc_scale=0.75)
    covariance = (7 * loc + 6 * far) / 13 + time_kernel(d, n)
    sigma = 0.09 + 0.85 * (noise(d.iloc[:n]) - 0.09)
    price = _robust_predict(covariance, y - mean[:n], mean[n:], sigma, 1.85)
    peer, confidence = comparable_prices(d, y, mean)
    others = {}
    if "context" in variants:
        others["context"] = _robust_predict(
            covariance + housing_kernel(d, n), y - mean[:n], mean[n:], sigma, 1.85
        )
    if any(key in variants for key in ("prior_only", "weights_only", "weighted")):
        shift, sd = sale_parameters(d)
        for key in ("prior_only", "weights_only", "weighted"):
            if key not in variants:
                continue
            location = mean if key == "weights_only" else mean + shift
            std, delta = (sigma, 1.85) if key == "prior_only" else (sd[:n], 1.5)
            others[key] = _robust_predict(covariance, y - location[:n], location[n:], std, delta)
    return price, peer, confidence, others


def estimate(d, y):
    """Return the Market estimate, comparable sales and the corresponding support."""
    return _estimates(d, y, ())[:3]


def market_predictions(x, y, q, seed, lookup, variants=()):
    """Compute a time-aware forecast and a comparable-sales adjustment.

    Low-condition properties (OverallCond <= 4) keep the adaptive estimate
    before adding comparables. Large partial sales retain the original fallback.
    """
    if not set(variants).issubset(VARIANTS):
        raise ValueError("Unknown market variant")
    if lookup is None:
        raise ValueError("Market estimates require coordinates")
    frame = predict_log(x, y, q, seed, lookup)
    baseline = frame.adaptive.to_numpy()
    without_time = baseline.copy()
    with_time = baseline.copy()
    full = baseline.copy()
    adjusted = {name: baseline.copy() for name in variants}
    unguarded = baseline.copy()
    weights = np.zeros(len(q))
    keep = ~exceptional(x)
    select = ~exceptional(q)
    if select.any():
        regular = q[select]
        combined = pd.concat([x[keep], regular], ignore_index=True)
        d = design_frame(combined)
        d[["Longitude", "Latitude"]] = locations(combined, lookup)
        price, peer, support, alternatives = _estimates(d, np.asarray(y)[keep], variants)
        base = frame.loc[select].reset_index(drop=True)
        mix = WEIGHTS["spatial"]

        def combine(kernel):
            structural = (mix["local"] + mix["district"]) * kernel
            structural += mix["boost"] * base.boost.to_numpy() + mix["svr"] * base.svr.to_numpy()
            return adapt_mix(
                regular, base.assign(local=kernel, district=kernel, ensemble=structural)
            )

        time = combine(price)
        weight = 0.12 * support
        weights[select] = weight
        unguarded[select] = time + weight * (peer - time)
        time = np.where(regular.OverallCond.to_numpy() <= 4, baseline[select], time)
        without_time[select] += weight * (peer - baseline[select])
        with_time[select] = time
        full[select] = time + weight * (peer - time)
        for key, estimate_log in alternatives.items():
            local = np.where(
                regular.OverallCond.to_numpy() <= 4, baseline[select], combine(estimate_log)
            )
            adjusted[key][select] = local + weight * (peer - local)
    result = pd.DataFrame(
        {
            "adaptive": baseline,
            "peers_only": without_time,
            "time_only": with_time,
            "unguarded": unguarded,
            "market": full,
            "peer_weight": weights,
        }
    )
    for key, values in adjusted.items():
        result[key] = values
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Non-finite price or comparable weight")
    return result
