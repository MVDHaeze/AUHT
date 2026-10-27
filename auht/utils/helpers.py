import inspect
import numpy as np


# filter the simulation dictionary to only include keys that are valid parameters for the function, keep simulation parameters in one place, and avoid passing unknown parameters to the function
def subset_for(func: callable, d: dict, strict: bool = False):
    """filters args list for function"""
    params = inspect.signature(func).parameters
    unknown = set(d) - set(params)
    if strict and unknown:
        raise ValueError(f"Unknown arguments: {unknown}")
    return {k: v for k, v in d.items() if k in params}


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


def compute_snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    """Compute signal-to-noise ratio in decibels."""
    return 10.0 * np.log10(np.var(signal) / np.var(noise))
