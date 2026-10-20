"""Soft-thresholding and MATLAB-compatible Fibonacci GCV search."""

from __future__ import annotations

import numpy as np


def soft_threshold(values: np.ndarray, threshold: float) -> np.ndarray:
    return np.sign(values) * np.maximum(np.abs(values) - threshold, 0.0)


def gcv_soft(values: np.ndarray, threshold: float) -> float:
    shrunk = soft_threshold(values, threshold)
    nonzero = np.count_nonzero(np.abs(values) > threshold)
    if nonzero == values.size:
        return 0.0
    return (
        values.size * (np.linalg.norm(shrunk - values) / (values.size - nonzero)) ** 2
    )


def min_gcv_soft(
    values: np.ndarray,
    max_threshold: float | None = None,
    min_threshold: float | None = None,
    m: int = 50,
) -> tuple[np.ndarray, float]:
    """Minimize GCV for soft thresholding with MATLAB's Fibonacci search."""
    values = np.asarray(values, dtype=float)
    maximum = float(np.max(np.abs(values))) if max_threshold is None else max_threshold
    minimum = maximum / m if min_threshold is None else min_threshold

    f0, f1, f2 = 1, 1, 2
    n_iterations = 1
    a, b = minimum, maximum
    while (b - a) / f2 > 1.0e-4:
        f0, f1, f2 = f1, f2, f1 + f2
        n_iterations += 1

    first_move = False
    while not first_move:
        v = a + (f1 / f2) * (b - a)
        fv = gcv_soft(values, v)
        u = a + (f0 / f2) * (b - a)
        fu = gcv_soft(values, u)
        for _ in range(n_iterations - 1):
            if fu > fv:
                a = u
                u, fu = v, fv
                v = b - u + a
                fv = gcv_soft(values, v)
                first_move = True
            else:
                b = v
                v, fv = u, fu
                u = a + b - v
                fu = gcv_soft(values, u)
        if b < 1.0e-10:
            first_move = True
        a = b / m

    threshold = b
    return soft_threshold(values, threshold), threshold
