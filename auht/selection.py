"""Tree selection, prediction error, cross-validation, and mirror correction."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .transform import fauht1d, fauht1d_from_refinement


def max_mass_subtree(
    weights: np.ndarray, parents: np.ndarray, max_nodes: int | None = None
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Find the maximum-weight rooted subtree for every size."""
    weights = np.asarray(weights, dtype=float).reshape(-1)
    parents = np.asarray(parents, dtype=int).reshape(-1)
    n = weights.size
    max_nodes = n if max_nodes is None else min(int(max_nodes), n)
    children = [[] for _ in range(n)]
    for node, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(node)

    def solve(node: int) -> tuple[np.ndarray, list[list[int]]]:
        masses = np.array([-np.inf, weights[node]], dtype=float)
        trees: list[list[int]] = [[], [node]]
        for child in children[node]:
            child_masses, child_trees = solve(child)
            combined = np.full(len(masses) + len(child_masses) - 1, -np.inf)
            combined_trees: list[list[int]] = [[] for _ in combined]
            combined[1] = masses[1]
            combined_trees[1] = trees[1].copy()
            for parent_size in range(1, len(masses)):
                for child_size in range(1, len(child_masses)):
                    size = parent_size + child_size
                    candidate = masses[parent_size] + child_masses[child_size]
                    if candidate > combined[size]:
                        combined[size] = candidate
                        combined_trees[size] = trees[parent_size] + child_trees[child_size]
            masses, trees = combined, combined_trees
        return masses, trees

    masses, trees = solve(0)
    masses = masses[1 : max_nodes + 1]
    return masses, [np.asarray(tree, dtype=int) for tree in trees[1 : max_nodes + 1]]


def sample_prediction_error(
    subtrees: Iterable[np.ndarray], coefficients: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Compute identity-design prediction error for selected coefficients."""
    coefficients = np.asarray(coefficients, dtype=float).reshape(-1)
    target = np.asarray(target, dtype=float).reshape(-1)
    errors = []
    for subtree in subtrees:
        fitted = np.zeros_like(coefficients)
        active = np.asarray(subtree, dtype=int)
        fitted[active] = coefficients[active]
        errors.append(np.mean((target - fitted) ** 2))
    return np.asarray(errors)


def cv_sparse_selection(
    y: np.ndarray,
    transform: np.ndarray,
    subtrees: Iterable[np.ndarray],
    nleaveout: int,
) -> np.ndarray:
    """Port ``CVsparseselection`` for an explicit transform matrix."""
    y = np.asarray(y, dtype=float).reshape(-1)
    transform = np.asarray(transform, dtype=float)
    inverse = np.linalg.inv(transform)
    n = y.size
    nfolds = n // int(nleaveout)
    yy = np.repeat(y[:, None], nfolds, axis=1)
    extended = np.r_[y[1], y, y[-2]]
    incidence = np.zeros((n, nfolds), dtype=float)
    for fold in range(nfolds):
        indices = np.arange(fold, n, nfolds)
        incidence[indices, fold] = 1.0
        yy[indices, fold] = (extended[indices] + extended[indices + 2]) / 2.0

    transformed = transform @ yy
    subtrees = list(subtrees)
    errors = np.empty(len(subtrees))
    for index, subtree in enumerate(subtrees):
        selected = np.asarray(subtree, dtype=int)
        selected_coefficients = np.zeros_like(transformed)
        selected_coefficients[selected] = transformed[selected]
        reconstructed = inverse @ selected_coefficients
        prediction = np.sum(incidence * reconstructed, axis=1)
        errors[index] = np.mean((prediction - y) ** 2)
    return errors


def mirror_correction(
    x: np.ndarray, gamma: float, sizes: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Estimate the AUHT mirror correction with one Monte Carlo draw."""
    z = rng.standard_normal(len(x))
    coefficients, splits, parents = fauht1d(x, z, gamma)
    transform = fauht1d_from_refinement(x, np.eye(len(x)), splits)
    scale = np.sqrt(np.diag(transform @ transform.T))
    normalized = coefficients / np.where(scale > np.finfo(float).eps, scale, 1.0)
    masses, _ = max_mass_subtree(normalized**2, parents, int(np.max(sizes)))
    sizes = np.asarray(sizes, dtype=int)
    return (masses[sizes - 1] - sizes) / len(x)
