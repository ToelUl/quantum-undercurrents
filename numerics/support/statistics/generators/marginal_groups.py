"""Numerical grouping of marginal weights for the triangle calculations."""

import numpy as np


TRIANGLE_TOLERANCE = 1e-10


def weight_groups(weights, tolerance=TRIANGLE_TOLERANCE):
    """Return original indices in ascending-weight groups of diameter at most tolerance.

    Start each group at the smallest unassigned weight. Compare later weights
    with that fixed minimum so a chain of small gaps cannot join distant ends.
    The tolerance is absolute in probability units.
    """
    values = np.asarray(weights, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("Marginal weights must be a finite one-dimensional array.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("The absolute tolerance must be finite and nonnegative.")

    groups = []
    for index in np.argsort(values, kind="stable").tolist():
        if not groups or values[index] - values[groups[-1][0]] > tolerance:
            groups.append([index])
        else:
            groups[-1].append(index)
    return groups
