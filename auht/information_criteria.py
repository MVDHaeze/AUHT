from collections.abc import Iterable
import numpy as np


def compute_mse_against_target(
    coefficients: np.ndarray,
    target: np.ndarray,
    subtrees: Iterable[np.ndarray] | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Return eaither the MSE (normalized=True) or the SSE (normalized=False) for provided models against a specific target (either the true signal or a noisy version).
    subtrees=None : nested models, coefficient j added at step j (bottom-up, root-first)
    subtrees=list : index arrays into the coefficient vector (top-down - legacy matlab code)
    """
    coef = np.asarray(coefficients, dtype=float).reshape(-1)
    truth = np.asarray(target, dtype=float).reshape(-1)

    # SSE of the model that keeps coefficient j for j in S and sets it to 0 otherwise:
    #   sum_{j in S} (truth_j - coef_j)^2 + sum_{j not in S} truth_j^2
    # Every term is >= 0, so nothing cancels (unlike total - sum(gain)).
    kept = (truth - coef) ** 2
    dropped = truth**2

    if subtrees is None:
        tail = np.cumsum(dropped[::-1])[::-1]  # tail[j] = sum_{i >= j} truth_i^2
        sse = np.cumsum(kept) + np.r_[tail[1:], 0.0]
    else:
        sse = np.empty(len(list(subtrees)))
        for m, subtree in enumerate(subtrees):
            mask = np.zeros(coef.size, dtype=bool)
            mask[np.asarray(subtree, dtype=int)] = True
            sse[m] = np.where(mask, kept, dropped).sum()

    return sse / coef.size if normalize else sse


def compute_information_criteria(
    sse: np.ndarray, kappas: np.ndarray, nu: np.ndarray, n: int, stdev: float = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mallows' Cp (naive and with adjusted df) and GCV, matching Threshlab MATLAB code and using SSE"""
    # cpk = sse / n + 2 * kappas / n * stdev**2 - stdev**2  # Naive Cp
    # gcvnu = (sse / n) / ((1 - nu / n) ** 2)
    cpk = (
        np.asarray(sse, dtype=float) / n + 2 * kappas / n * stdev**2 - stdev**2
    )  # Naive Cp
    sse, nu = np.asarray(sse, dtype=float), np.asarray(nu, dtype=float)
    shrink = 1 - nu / n
    gcvnu = np.full(sse.shape, np.inf)  # GCV is undefined once nu >= n
    ok = shrink > 0
    gcvnu[ok] = (sse[ok] / n) / shrink[ok] ** 2
    cpnu = sse / n + 2 * nu / n * stdev**2 - stdev**2  # adjusted Cp (lambda)
    return cpk, gcvnu, cpnu
