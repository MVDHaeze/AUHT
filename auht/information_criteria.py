from collections.abc import Iterable
import numpy as np


def compute_mse_on_sample_s(
    subtrees: Iterable[np.ndarray],
    coefficients: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Compute the MSE for each subtrees"""
    coefficients = np.asarray(coefficients, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    errors = []
    for subtree in subtrees:
        fitted = np.zeros_like(coefficients)
        active = np.asarray(subtree, dtype=int)
        fitted[active] = coefficients[active]
        errors.append(np.mean((target - fitted) ** 2))
    return np.asarray(errors)


def compute_information_criteria(
    sse: np.ndarray, kappas: np.ndarray, nu: np.ndarray, n: int, stdev: float = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mallows' Cp (naive and with adjusted df) and GCV, matching Threshlab MATLAB code and using MSE"""
    cpk = sse / n + 2 * kappas / n * stdev**2 - stdev**2  # Naive Cp
    gcvnu = (sse / n) / ((1 - nu / n) ** 2)
    cpnu = sse / n + 2 * nu / n * stdev**2 - stdev**2  # adjusted Cp (lambda)
    return cpk, gcvnu, cpnu
