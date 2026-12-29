"""Model local housing stock without any sale prices or query-to-query links."""

import numpy as np
from scipy.spatial.distance import cdist

from .kernels import columns


def local_housing(d, n):
    """Build neighborhood attributes for each row, using only the first n homes."""
    xy = columns(d, {"Longitude": 82.7, "Latitude": 111.1})
    km = cdist(xy, xy[:n])
    homes = d.iloc[:n]
    attrs = np.column_stack(
        [
            homes.q / 2,
            homes.c / 2,
            homes["size"],
            homes.age2,
            homes.unit,
            homes.closed,
            homes.adjacent,
            homes.MSZoning.ne("RL"),
        ]
    )
    center = attrs.mean(axis=0)

    def smooth(length):
        # Exclude the target site even when a coordinate appears more than once.
        w = np.exp(-km / length) * (km > 0.001)
        count = w.sum(axis=1)
        features = (w @ attrs + 0.8 * center) / (count[:, None] + 0.8)
        features = np.column_stack([features, np.log1p(count)])
        std = features[:n].std(axis=0).clip(0.09)
        return np.clip((features - features[:n].mean(axis=0)) / std, -3, 3)

    close = smooth(0.095)
    area = smooth(0.27)
    return np.column_stack([(close + area) / 2, (close - area)[:, :4]])


def housing_kernel(d, n):
    features = 0.012 * local_housing(d, n)
    return features @ features[:n].T
