"""Tree selection, prediction error, cross-validation, and mirror correction."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from .transform import bottom_up_sse_trace, fauht1d
from .utils.utils import compute_information_criteria

BottomUpTreeBuilder = Callable[..., tuple[dict, list[dict], float]]


@dataclass
class BottomUpSelection:
    """Selection curves and the bottom-up reconstruction chosen by adjusted Cp."""

    sizes: np.ndarray
    prediction_error: np.ndarray
    oracle_prediction_error: np.ndarray
    mirror_correction: np.ndarray
    nu: np.ndarray
    cpk: np.ndarray
    gcvnu: np.ndarray
    cpnu: np.ndarray
    cv: np.ndarray
    i_cp: int
    i_gcv: int
    i_cv: int | None
    selected_size: int
    selected_fit: np.ndarray


def _sse_curve(
    signal: np.ndarray, merged_trees: list[dict], global_mean: float
) -> np.ndarray:
    """Residual SSE of the root-first models with 1 to n - 1 pieces."""
    return np.r_[
        np.sum((signal - global_mean) ** 2),
        list(bottom_up_sse_trace(merged_trees, global_mean, signal)),
    ][: signal.size - 1]


def _bottom_up_cv(
    y: np.ndarray,
    merged_trees: list[dict],
    nleaveout: int,
) -> np.ndarray:
    """Cross-validate the nested bottom-up partitions by interpolating each fold."""
    n = y.size
    nfolds = n // nleaveout
    errors = np.zeros(n)
    extended = np.r_[y[1], y, y[-2]]

    for fold in range(nfolds):
        held_out = np.arange(fold, n, nfolds)
        training_signal = y.copy()
        training_signal[held_out] = (extended[held_out] + extended[held_out + 2]) / 2.0
        prefix = np.r_[0.0, np.cumsum(training_signal)]
        prediction = np.full(n, np.mean(training_signal))
        residual = prediction[held_out] - y[held_out]
        fold_error = float(residual @ residual)
        errors[0] += fold_error

        for step, node in enumerate(reversed(merged_trees), start=1):
            for child in (node["left"], node["right"]):
                start, end = child["start"], child["end"]
                mean = (prefix[end] - prefix[start]) / (end - start)
                idx = held_out[
                    np.searchsorted(held_out, start) : np.searchsorted(held_out, end)
                ]
                if idx.size:
                    old = prediction[idx] - y[idx]
                    new = mean - y[idx]
                    fold_error += float(new @ new - old @ old)
                    prediction[idx] = mean
            errors[step] += fold_error

    return errors[:-1] / n


def bottom_up_mirror_correction(
    sample_size: int,
    tree_builder: BottomUpTreeBuilder,
    *,
    q: float = 1.0,
    contrast_merged: str = "highest",
    repetitions: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Estimate bottom-up model-size mirror corrections from standard normal noise."""
    if sample_size < 2:
        raise ValueError("sample_size must be at least 2")
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")
    rng = np.random.default_rng() if rng is None else rng
    sizes = np.arange(1, sample_size)
    correction = np.zeros(sample_size - 1)

    for _ in range(repetitions):
        noise = rng.standard_normal(sample_size)
        _, merged_trees, global_mean = tree_builder(
            noise, q=q, contrast_merged=contrast_merged
        )
        residual_sse = _sse_curve(noise, merged_trees, global_mean)
        explained_mass = np.sum(noise**2) - residual_sse
        correction += (explained_mass - sizes) / sample_size

    return correction / repetitions


def bottom_up_selection(
    y: np.ndarray,
    tree_builder: BottomUpTreeBuilder,
    *,
    target: np.ndarray | None = None,
    q: float = 1.0,
    contrast_merged: str = "highest",
    nleaveout: int | None = None,
    cross_validate: bool = True,
    mirror_repetitions: int = 1,
    rng: np.random.Generator | None = None,
) -> BottomUpSelection:
    """Select bottom-up model size using CV and mirror-adjusted Cp/GCV.

    The builder should be ``build_bottom_up_tree``. Models are the root-first
    reconstructions with 1 through ``len(y) - 1`` constant pieces.
    ``target``, when supplied, is used only for the oracle prediction-error
    curve. By default CV uses half-sample folds; set ``cross_validate=False``
    to skip it.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    n = y.size
    if n < 2:
        raise ValueError("y must contain at least two observations")
    if target is not None:
        target = np.asarray(target, dtype=float).reshape(-1)
        if target.size != n:
            raise ValueError("target and y must have the same length")
    if nleaveout is not None and not 1 <= nleaveout <= n:
        raise ValueError("nleaveout must be between 1 and len(y)")
    if cross_validate and nleaveout is None:
        nleaveout = max(1, n // 2)

    _, merged_trees, global_mean = tree_builder(y, q=q, contrast_merged=contrast_merged)
    sizes = np.arange(1, n)
    residual_sse = _sse_curve(y, merged_trees, global_mean)
    prediction_error = residual_sse / n
    oracle_prediction_error = (
        np.full(sizes.shape, np.nan)
        if target is None
        else _sse_curve(target, merged_trees, global_mean) / n
    )

    mirror = bottom_up_mirror_correction(
        n,
        tree_builder,
        q=q,
        contrast_merged=contrast_merged,
        repetitions=mirror_repetitions,
        rng=rng,
    )
    nu = sizes + mirror * n
    cpk, gcvnu, cpnu = compute_information_criteria(prediction_error, sizes, nu, n)

    cv = (
        _bottom_up_cv(y, merged_trees, nleaveout)
        if cross_validate
        else np.full(n - 1, np.nan)
    )

    # The hierarchy is a complete binary tree, expanded in root-first order.
    i_cp = int(np.argmin(cpnu))
    i_gcv = int(np.argmin(gcvnu))
    i_cv = int(np.argmin(cv)) if cross_validate else None
    selected_fit = np.full(n, global_mean)
    for node in reversed(merged_trees[n - 1 - i_cp :]):
        for child in (node["left"], node["right"]):
            selected_fit[child["start"] : child["end"]] = child["mean"]

    return BottomUpSelection(
        sizes=sizes,
        prediction_error=prediction_error,
        oracle_prediction_error=oracle_prediction_error,
        mirror_correction=mirror,
        nu=nu,
        cpk=cpk,
        gcvnu=gcvnu,
        cpnu=cpnu,
        cv=cv,
        i_cp=i_cp,
        i_gcv=i_gcv,
        i_cv=i_cv,
        selected_size=int(sizes[i_cp]),
        selected_fit=selected_fit,
    )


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
