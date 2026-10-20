import numpy as np


def _make_grid(n: int) -> np.ndarray:
    """Generate a one-dimensional grid of n points in [0, 1]."""
    if n < 2:
        return np.zeros(n, dtype=float)
    return np.linspace(0.0, 1.0, n)


def _staircase(x: np.ndarray, steps: np.ndarray, values: np.ndarray) -> np.ndarray:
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


def generate_signal(
    samplesize: int = 3000,
    seed: int = 0,
    steps: int = 17,
    noise: str = "gaussian",
    *,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a synthetic signal with a staircase structure and additive Gaussian noise."""
    if rng is None:
        rng = np.random.default_rng(seed)
    x = _make_grid(samplesize)
    knots = np.sort(rng.random(steps))
    values = np.arange(1, steps + 1, dtype=float)
    mu = _staircase(
        x, knots, values
    )  # step function with knots and values, mu = f(x) = sum_{i=1}^{steps} values[i] * 1_{x >= knots[i]}
    mu = mu - 2 * np.floor(
        mu / 2
    )  # make the function periodic with period 2, mu = f(x) mod 2, pq pas mu % 2?
    if noise == "gaussian":
        y = mu + rng.standard_normal(samplesize)
    else:
        raise ValueError(f"Unsupported noise type: {noise}")

    return x, mu, y
