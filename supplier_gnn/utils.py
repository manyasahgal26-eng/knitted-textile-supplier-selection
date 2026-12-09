"""Numerical helpers for supplier feature preparation."""

import numpy as np


def minmax_normalise(values: np.ndarray) -> np.ndarray:
    """Scale a feature to [0, 1], mapping constant features to zero."""
    minimum = values.min()
    span = values.max() - minimum
    if span == 0:
        return np.zeros_like(values, dtype=float)
    return (values - minimum) / span
