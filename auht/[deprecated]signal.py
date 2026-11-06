

# def _staircase(x: np.ndarray, steps: np.ndarray, values: np.ndarray) -> np.ndarray:
#     """Compute the right-continuous step function defined by steps and values at points x."""
#     x = np.asarray(x, dtype=float)
#     steps = np.asarray(steps, dtype=float).reshape(-1)
#     values = np.asarray(values, dtype=float)
#     if steps.size != values.size:
#         raise ValueError("steps and values must have the same length")
#     indices = np.searchsorted(steps, x, side="right") - 1
#     result = np.zeros_like(x, dtype=float)
#     valid = indices >= 0
#     result[valid] = values[np.minimum(indices[valid], values.size - 1)]
#     return result


# def generate_signal_checkerboard(
#     sample_size: int | None = None,
#     seed: int = 0,
#     n_knots: int = 17,
#     *,
#     ndim: int = 1,
#     rng: np.random.Generator | None = None,
# ) -> tuple[np.ndarray | tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
#     """Generate a synthetic 1D or 2D staircase signal with additive Gaussian noise.

#     Random knots on each axis split [0, 1]^ndim into rectangular cells. The cell
#     value is the sum over axes of the number of knots passed, taken mod 2
#     (a 1D alternating staircase, or a 2D checkerboard of random rectangles).

#     Parameters
#     ----------
#     sample_size : points per axis. Defaults to 3000 (ndim=1) or 300 (ndim=2).
#     ndim : 1 or 2.

#     Returns
#     -------
#     x  : the 1D grid if ndim == 1, else a tuple (x1, x2) of 1D grids.
#     mu : noiseless signal, shape (sample_size,) or (sample_size, sample_size).
#     y  : mu + N(0, 1) noise, same shape as mu.
#     """
#     if ndim not in (1, 2):
#         raise ValueError("ndim must be 1 or 2")
#     if sample_size is None:
#         sample_size = 3000 if ndim == 1 else 300
#     if rng is None:
#         rng = np.random.default_rng(seed)

#     grids = tuple(_make_grid(sample_size) for _ in range(ndim))
#     # Per-axis staircase: number of knots <= x, computed once per axis in O(n log k).
#     counts = [
#         np.searchsorted(np.sort(rng.random(n_knots)), g, side="right") for g in grids
#     ]
#     # np.ix_ reshapes the 1D count vectors so that summing them broadcasts to the full
#     # grid (a no-op for ndim=1), avoiding any meshgrid or 2D searchsorted.
#     mu = (sum(np.ix_(*counts)) % 2).astype(float)
#     y = mu + rng.standard_normal(size=mu.shape)
#     return (grids[0] if ndim == 1 else grids), mu, y
