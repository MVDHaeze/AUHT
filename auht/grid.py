"""Grid and signal-construction helpers."""

from __future__ import annotations

import numpy as np


def make_grid(n: int) -> np.ndarray:
    """Generate a one-dimensional grid of ``n`` points in [0, 1]."""
    if n < 2:
        return np.zeros(n, dtype=float)
    return np.linspace(0.0, 1.0, n)


def staircase(xx: np.ndarray, knots: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Evaluate the right-continuous step function defined by ``knots`` and ``values`` at the points ``xx``."""
    xx = np.asarray(xx, dtype=float)
    knots = np.asarray(knots, dtype=float).reshape(-1)
    values = np.asarray(values, dtype=float)
    if knots.size != values.size:
        raise ValueError("knots and values must have the same length")
    indices = np.searchsorted(knots, xx, side="right") - 1
    result = np.zeros_like(xx, dtype=float)
    valid = indices >= 0
    result[valid] = values[np.minimum(indices[valid], values.size - 1)]
    return result


def init_moments(x: np.ndarray) -> np.ndarray:
    """Compute finest-scale integration weights for a one-dimensional grid."""
    x = np.asarray(x, dtype=float).reshape(-1)
    edges = np.empty(x.size + 1, dtype=float)
    edges[0] = x[0]
    edges[-1] = x[-1]
    edges[1:-1] = (x[:-1] + x[1:]) / 2.0
    return np.diff(edges)
