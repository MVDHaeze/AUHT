import numpy as np


def make_grid(n: int) -> np.ndarray:
    """Generate a one-dimensional grid of n points in [0, 1]."""
    if n < 2:
        return np.zeros(n, dtype=float)
    return np.linspace(0.0, 1.0, n)


def staircase(x: np.ndarray, steps: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Compute the right-continuous step function defined by steps and values at points x."""
    x = np.asarray(x, dtype=float)
    steps = np.asarray(steps, dtype=float).reshape(-1)
    values = np.asarray(values, dtype=float)
    if steps.size != values.size:
        raise ValueError("steps and values must have the same length")
    indices = np.searchsorted(steps, x, side="right") - 1
    result = np.zeros_like(x, dtype=float)
    valid = indices >= 0
    result[valid] = values[np.minimum(indices[valid], values.size - 1)]
    return result


def init_moments(x: np.ndarray) -> np.ndarray:
    """Compute grid point weights for a one-dimensional grid."""
    x = np.asarray(x, dtype=float).reshape(-1)
    edges = np.empty(
        x.size + 1, dtype=float
    )  # Compute the edge points of the intervals.
    edges[0] = x[0]  # first edge = first grid point
    edges[-1] = x[-1]  # last edge = last grid point
    edges[1:-1] = (
        x[:-1] + x[1:]
    ) / 2.0  # others edges = midpoints of adjacent grid points
    return np.diff(
        edges
    )  # return the legnths between the egdes = weight of the grid points
