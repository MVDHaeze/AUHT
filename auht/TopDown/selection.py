"""Tree selection, prediction error, cross-validation, and mirror correction."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from ..transform import fauht1d


def _merge(p: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(max, +) merge of a partial parent table with one child table.

    Entry ``i`` of a table is the best mass of a rooted subtree with ``i``
    nodes (index 0 is unused).  Returns the merged table and, for every size,
    the number of nodes taken from the child (0 means "child not used").
    Ties resolve exactly like the original nested loops (smallest parent size).
    """
    lp, lc = p.size, c.size
    out = np.full(lp + lc - 1, -np.inf)
    out[1] = p[1]
    take = np.zeros(lp + lc - 1, dtype=np.int32)
    if lc <= lp:  # loop over the smaller table, vectorise over the larger one
        for cs in range(lc - 1, 0, -1):
            seg = out[1 + cs : lp + cs]
            cand = p[1:] + c[cs]
            better = cand > seg
            np.copyto(seg, cand, where=better)
            np.copyto(take[1 + cs : lp + cs], cs, where=better)
    else:
        child_sizes = np.arange(1, lc, dtype=np.int32)
        for ps in range(1, lp):
            seg = out[ps + 1 : ps + lc]
            cand = p[ps] + c[1:]
            better = cand > seg
            np.copyto(seg, cand, where=better)
            np.copyto(take[ps + 1 : ps + lc], child_sizes, where=better)
    return out, take


def _solve_tree(weights: np.ndarray, parents: np.ndarray, keep_choices: bool):
    n = weights.size
    children: list[list[int]] = [[] for _ in range(n)]
    for node, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(node)
    order = [0]
    for node in order:  # breadth-first, parents before children (no recursion)
        order.extend(children[node])
    tables: list[np.ndarray | None] = [None] * n
    choices: list[list[np.ndarray]] = [[] for _ in range(n)]
    for node in reversed(order):
        table = np.array([-np.inf, weights[node]])
        for child in children[node]:
            table, take = _merge(table, tables[child])
            tables[child] = None
            if keep_choices:
                choices[node].append(take)
        tables[node] = table
    return tables[0], order, children, choices


def max_mass_values(
    weights: np.ndarray, parents: np.ndarray, max_nodes: int | None = None
) -> np.ndarray:
    """Maximum rooted-subtree mass for every size (no subtrees returned)."""
    weights = np.asarray(weights, dtype=float).reshape(-1)
    parents = np.asarray(parents, dtype=int).reshape(-1)
    max_nodes = weights.size if max_nodes is None else min(int(max_nodes), weights.size)
    table, *_ = _solve_tree(weights, parents, keep_choices=False)
    return table[1 : max_nodes + 1]


def max_mass_subtree(
    weights: np.ndarray, parents: np.ndarray, max_nodes: int | None = None
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Find the maximum-weight rooted subtree for every size."""
    weights = np.asarray(weights, dtype=float).reshape(-1)
    parents = np.asarray(parents, dtype=int).reshape(-1)
    n = weights.size
    max_nodes = n if max_nodes is None else min(int(max_nodes), n)
    table, order, children, choices = _solve_tree(weights, parents, keep_choices=True)

    # Back-track *all* sizes at once: alloc[v, s] = nodes given to v's subtree
    # when the whole tree has s + 1 nodes (0 = v not selected).
    alloc = np.zeros((n, max_nodes), dtype=np.int32)
    alloc[0] = np.arange(1, max_nodes + 1)
    for node in order:
        remaining = alloc[node]
        for child, take in zip(reversed(children[node]), reversed(choices[node])):
            used = take[remaining]
            alloc[child] = used
            remaining = remaining - used
    selected = np.ascontiguousarray((alloc > 0).T)
    return table[1 : max_nodes + 1], [np.flatnonzero(row) for row in selected]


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
    """Port ``CVsparseselection`` for an explicit transform matrix.

    Each row ``i`` belongs to exactly one fold (``i % nfolds``), so only that
    fold's reconstruction is needed, and consecutive subtrees usually differ
    by a handful of nodes, so the prediction is updated incrementally.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    transform = np.asarray(transform, dtype=float)
    inverse = np.linalg.inv(transform)
    n = y.size
    nfolds = n // int(nleaveout)
    yy = np.repeat(y[:, None], nfolds, axis=1)
    extended = np.r_[y[1], y, y[-2]]
    for fold in range(nfolds):
        indices = np.arange(fold, n, nfolds)
        yy[indices, fold] = (extended[indices] + extended[indices + 2]) / 2.0
    transformed = transform @ yy
    # inverse_t[f][k] = column k of the inverse, restricted to fold f's rows
    inverse_t = [np.ascontiguousarray(inverse[f::nfolds].T) for f in range(nfolds)]
    del inverse

    subtrees = list(subtrees)
    errors = np.empty(len(subtrees))
    prediction = np.zeros(n)
    current = np.zeros(n, dtype=bool)
    for index, subtree in enumerate(subtrees):
        chosen = np.zeros(n, dtype=bool)
        chosen[np.asarray(subtree, dtype=int)] = True
        added = np.flatnonzero(chosen & ~current)
        removed = np.flatnonzero(current & ~chosen)
        for fold in range(nfolds):
            rows = prediction[fold::nfolds]  # view
            if added.size:
                rows += transformed[added, fold] @ inverse_t[fold][added]
            if removed.size:
                rows -= transformed[removed, fold] @ inverse_t[fold][removed]
        current = chosen
        errors[index] = np.mean((prediction - y) ** 2)
    return errors


def mirror_correction(
    x: np.ndarray, gamma: float, sizes: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Estimate the AUHT mirror correction with one Monte Carlo draw."""
    z = rng.standard_normal(len(x))
    coefficients, _, parents, scale = fauht1d(x, z, gamma, return_scales=True)
    normalized = coefficients / np.where(scale > np.finfo(float).eps, scale, 1.0)
    sizes = np.asarray(sizes, dtype=int)
    masses = max_mass_values(normalized**2, parents, int(np.max(sizes)))
    return (masses[sizes - 1] - sizes) / len(x)
