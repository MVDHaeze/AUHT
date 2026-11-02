from collections.abc import Iterable
import numpy as np


def compute_mse_on_sample_s(
    coefficients: np.ndarray,
    target: np.ndarray,
    subtrees: Iterable[np.ndarray] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Return eaither the MSE (normalized=True) or the SSE (normalized=False) of every subsetted model, in the orthonormal coefficient domain.
    subtrees=None : nested models, coefficient j added at step j (bottom-up, root-first)
    subtrees=list : index arrays into the coefficient vector (top-down)
    """
    coef = np.asarray(coefficients, dtype=float).reshape(-1)
    truth = np.asarray(target, dtype=float).reshape(-1)

    gain = 2 * coef * truth - coef**2  # SSE reduction from including coef j
    total = np.sum(truth**2)

    if subtrees is None:
        sse = total - np.cumsum(gain)
    else:
        sse = np.array(
            [total - gain[np.asarray(subtree, dtype=int)].sum() for subtree in subtrees]
        )

    return sse / coef.size if normalize else sse


def compute_information_criteria(
    sse: np.ndarray, kappas: np.ndarray, nu: np.ndarray, n: int, stdev: float = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mallows' Cp (naive and with adjusted df) and GCV, matching Threshlab MATLAB code and using MSE"""
    cpk = sse / n + 2 * kappas / n * stdev**2 - stdev**2  # Naive Cp
    gcvnu = (sse / n) / ((1 - nu / n) ** 2)
    cpnu = sse / n + 2 * nu / n * stdev**2 - stdev**2  # adjusted Cp (lambda)
    return cpk, gcvnu, cpnu
