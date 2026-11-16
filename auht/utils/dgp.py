import numpy as np


def _make_grid(n: int) -> np.ndarray:
    """Generate a one-dimensional grid of n points in [0, 1]."""
    return np.zeros(n) if n < 2 else np.linspace(0.0, 1.0, n)


def generate_signal(
    sample_size: int = 3000,
    seed: int = 0,
    n_knots: int = 17,
    *,
    ndim: int = 1,
    drift: bool = False,
    n_states: int | None = None,
    radius: float = 1.0,
    sigma: float = 1.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a piecewise-constant signal with Gaussian noise.
    ndim=1: alternating 0/1 staircase (k mod 2)
    ndim=2: path on a circle
    if drift=True -> random walk. Each knot adds an independent N(0, I_ndim) jump, so mu = cumsum(jumps) at k with the walk starting at 0.
    Returns x, mu, y where x is the grid, mu is the noiseless signal, and y = mu + N(0, sigma^2) noise.
    """
    if ndim not in (1, 2):
        raise ValueError("ndim must be 1 or 2")
    if rng is None:
        rng = np.random.default_rng(seed)

    x = _make_grid(sample_size)
    knots = np.sort(rng.random(n_knots))
    k = np.searchsorted(knots, x, side="right")  # knots passed, shape (n,)

    if drift:
        jumps = rng.standard_normal((n_knots + 1, ndim))
        jumps[0] = 0.0                      # start at the origin
        mu = np.cumsum(jumps, axis=0)[k]    # (n, dim): level after k knots
        if ndim == 1:
            mu = mu[:, 0]
    elif ndim == 1:
        mu = (k % 2).astype(float)
    else:
        theta = 2.0 * np.pi * k / (n_knots + 1 if n_states is None else n_states)
        mu = radius * np.column_stack((np.cos(theta), np.sin(theta)))

    y = mu + sigma * rng.standard_normal(size=mu.shape)
    return x, mu, y


def init_moments(x: np.ndarray) -> np.ndarray:
    """Compute grid point weights for a one-dimensional grid."""
    x = np.asarray(x, dtype=float).reshape(-1)
    edges = np.empty(x.size + 1, dtype=float)  # Compute the edge points of the intervals.
    edges[0] = x[0]  # first edge = first grid point
    edges[-1] = x[-1]  # last edge = last grid point
    edges[1:-1] = (x[:-1] + x[1:]) / 2.0  # others edges = midpoints of adjacent grid points
    return np.diff(edges)  # return the legnths between the egdes = weight of the grid points
