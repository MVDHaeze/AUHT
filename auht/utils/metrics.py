from collections.abc import Iterable
import numpy as np


def compute_snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    """Compute signal-to-noise ratio in decibels."""
    return 10.0 * np.log10(np.var(signal) / np.var(noise))


def compute_pe_against_target(
    coefficients: np.ndarray,
    target: np.ndarray,
    normalize: bool,
    subtrees: Iterable[np.ndarray] | None = None,
) -> np.ndarray:
    """Return eaither the MSE (normalized=True) or the SSE (normalized=False) for provided models against a specific target (either the true signal or a noisy version).
    subtrees=None : nested models, coefficient j added at step j (bottom-up, root-first)
    subtrees=list : index arrays into the coefficient vector (top-down - how the legacy matlab code handled it)
    """
    coef = np.asarray(coefficients, dtype=float).reshape(-1)
    truth = np.asarray(target, dtype=float).reshape(-1)

    # SSE = cumulative sum of kept coefficients + remaining dropped coef
    kept = (truth - coef) ** 2
    dropped = truth**2

    if (subtrees is None):  # compute the SSE for all nested models (bottom-up, root-first)
        tail = np.cumsum(dropped[::-1])[::-1]  # tail = cumulative sum of reversed dropped coefficients (from the end to the beginning) (tail = sum AFTER the index)
        sse = (np.cumsum(kept) + np.r_[tail[1:], 0.0])  # cumulative sum of kept coefficients, from the beginning to the end + the tail of dropped coefficients
    else:
        sse = np.empty(len(list(subtrees)))  # preallocate the array for the SSE values of each subtree and compute the SSE for each subtree (top-down, how the legacy matlab code handled it)
        for m, subtree in enumerate(subtrees):
            mask = np.zeros(coef.size, dtype=bool)
            mask[np.asarray(subtree, dtype=int)] = True
            sse[m] = np.where(mask, kept, dropped).sum()

    return sse / coef.size if normalize else sse


def compute_information_criteria(
    sse: np.ndarray, kappas: np.ndarray, nu: np.ndarray, n: int, stdev: float = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mallows' Cp (naive and with adjusted df) and GCV, matching Threshlab MATLAB code and using SSE"""
    cpk = (np.asarray(sse, dtype=float) / n + 2 * kappas / n * stdev**2 - stdev**2)  # Naive Cp
    sse, nu = np.asarray(sse, dtype=float), np.asarray(nu, dtype=float)
    shrink = 1 - nu / n
    gcvnu = np.full(sse.shape, np.inf)  # GCV is undefined once nu >= n
    ok = shrink > 0
    gcvnu[ok] = (sse[ok] / n) / shrink[ok] ** 2
    cpnu = sse / n + 2 * nu / n * stdev**2 - stdev**2  # adjusted Cp (lambda)
    return cpk, gcvnu, cpnu
