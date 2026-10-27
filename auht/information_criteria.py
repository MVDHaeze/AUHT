from collections.abc import Iterable
import numpy as np


def compute_sample_mse(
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


def compute_information_criteria(sample_mse: np.ndarray, sizes, nu, n, noise=1):
    """Mallows' Cp (naive and with adjusted df) and GCV, matching Threshlab MATLAB code and using MSE"""
    cpk = sample_mse + 2 * sizes / n * noise - noise  # Naive Cp
    gcvnu = (
        sample_mse / (1 - nu / n) ** 2 - noise
    )  # noise (=1) is used to adjust the graph
    cpnu = sample_mse + 2 * nu / n * noise - noise  # adjusted Cp (lambda)
    return cpk, gcvnu, cpnu
