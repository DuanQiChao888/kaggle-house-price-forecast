"""Priors and observation noise for different types of sale.

These constants are modeling choices, not measured population effects. Their
contributions are evaluated separately on the same held-out transactions.
"""

from .kernels import noise


def sale_parameters(d):
    """Return an adjustment to the prior log price and a positive noise scale."""
    normal = d.SaleCondition.eq("Normal").to_numpy()
    partial = d.SaleCondition.eq("Partial").to_numpy()
    unusual = d.SaleCondition.eq("Abnorml").to_numpy()
    contract = d.SaleType.isin(["ConLD", "CWD", "Con", "Oth", "COD"]).to_numpy()
    low_quality = d.OverallQual.le(4).to_numpy()
    high_quality = d.OverallQual.ge(8).to_numpy()
    worn = d.OverallCond.le(4).to_numpy()
    conventional = (
        normal
        & d.SaleType.eq("WD").to_numpy()
        & ~worn
        & ~high_quality
        & ~low_quality
        & d.FunctionalScore.eq(8).to_numpy()
    )
    # Common sales contribute more. A larger standard deviation reduces influence.
    sigma = 0.09 + 0.85 * (noise(d) - 0.09)
    sigma += (
        0.032 * partial
        + 0.018 * unusual
        + 0.028 * contract
        + 0.016 * worn
        + 0.018 * high_quality
        + 0.022 * low_quality
        + 0.040 * d.MSZoning.eq("C (all)").to_numpy()
        - 0.014 * conventional
    )
    shift = (
        0.025 * partial * d.Age.le(2).to_numpy()
        + 0.025 * contract
        - 0.015 * unusual
        - 0.028 * d.SaleCondition.eq("Family").to_numpy()
        + 0.018 * d.OverallQual.ge(9).to_numpy()
    )
    return shift, 0.81 * sigma
