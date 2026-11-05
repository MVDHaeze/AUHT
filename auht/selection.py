"""Tree selection, prediction error, cross-validation, and mirror correction."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .transform import fauht1d
from .information_criteria import (
    compute_information_criteria,
    compute_mse_against_target,
)
from .build_tree import forward_bottom_up_tree
from .oracle_tree import oracle_pe, bottom_up_parents


@dataclass
class BottomUpSelection:
    """Selection curves and the bottom-up reconstruction chosen by adjusted Cp."""

    sizes: np.ndarray
    prediction_error: np.ndarray
    sse_on_oracle: np.ndarray
    mirror_correction: np.ndarray
    nu: np.ndarray
    cpk: np.ndarray
    gcvnu: np.ndarray
    cpnu: np.ndarray
    cv_half: np.ndarray
    cv_refit: np.ndarray
    i_cp: int
    i_gcv: int
    i_cv_half: int
    i_cv_refit: int
    selected_size: int
    selected_fit: np.ndarray


def _interval_mean(prefix: np.ndarray, start: int, end: int) -> float:
    return (prefix[end] - prefix[start]) / (end - start)


def build_1d(signal):
    """build(signal) -> (merged_trees, perm); perm=None means identity (1-D)."""
    _, merged, _ = forward_bottom_up_tree(signal)
    return merged, None


def bottom_up_cv_refit(y, build=build_1d, nfolds=2, folds=None, impute=None):
    """Leak-free CV curve; same length / normalisation as _bottom_up_cv.

    folds:  index arrays (in the ORIGINAL observation order) held out in turn.
    impute: impute(held_out, y) -> replacement values, from training points only.
    2-D: build = lambda s: tree + linearize (perm), folds/impute from
         graph_tree.make_graph_cv(neighbors, np.arange(n), folds_pixel).
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    n = y.size
    if folds is None:
        folds = [np.arange(f, n, nfolds) for f in range(nfolds)]
        ext = np.r_[y[1], y, y[-2]]
        impute = lambda held, _y: (ext[held] + ext[held + 2]) / 2.0

    errors = np.zeros(n)
    for held in folds:
        train = y.copy()
        train[held] = impute(held, y)  # uses training values only
        merged, perm = build(train)  # the tree never sees the held-out values
        perm = np.arange(n) if perm is None else perm
        inv = np.empty(n, dtype=int)
        inv[perm] = np.arange(n)
        y_p, train_p = y[perm], train[perm]
        held_p = np.sort(inv[held])

        prefix = np.r_[0.0, np.cumsum(train_p)]
        prediction = np.full(n, train_p.mean())
        residual = prediction[held_p] - y_p[held_p]
        err = float(residual @ residual)
        errors[0] += err
        for step, node in enumerate(reversed(merged), start=1):
            for child in (node["left"], node["right"]):
                s, e = child["start"], child["end"]
                mean = _interval_mean(prefix, s, e)
                idx = held_p[np.searchsorted(held_p, s) : np.searchsorted(held_p, e)]
                if idx.size:
                    old = prediction[idx] - y_p[idx]
                    new = mean - y_p[idx]
                    err += float(new @ new - old @ old)
                    prediction[idx] = mean
            errors[step] += err
    return errors[:-1] / n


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
                mean = _interval_mean(prefix, start, end)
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


def mirror_correction(
    x: np.ndarray,
    gamma: float,
    kappas: np.ndarray,
    rng: np.random.Generator,
    method: str = "c2f",
    mc_n_draws: int = 1,
) -> np.ndarray:
    """AUHT mirror correction (null / pure-noise draws), averaged over n_draws.

    method="c2f": top-down, tree built by fauht1d on the noise, best-subtree mass.
    method="f2c": bottom-up, tree built by forward_bottom_up_tree on the noise,
                  mass = n*mean^2 + cumulative sum of squared Haar coefs (root-first).
    Returns (mass - kappas) / n, so that nu = kappas + correction * n.
    """
    if method not in ("f2c", "c2f"):
        raise ValueError("method should be 'f2c' or 'c2f'")

    n = len(x)
    kappas = np.asarray(kappas, dtype=int)
    masses = np.zeros(len(kappas))

    for _ in range(mc_n_draws):
        z = rng.standard_normal(n)

        if method == "c2f":
            coefficients, _, parents, scale = fauht1d(x, z, gamma, return_scales=True)
            normalized = coefficients / np.where(
                scale > np.finfo(float).eps, scale, 1.0
            )
            draw = best_subtree_gains(normalized**2, parents, int(np.max(kappas)))

        else:  # f2c
            _, trees, gmean = forward_bottom_up_tree(z)
            coef2 = np.array(
                [node["coef"] ** 2 for node in reversed(trees)]
            )  # root-first
            draw = (
                n * gmean**2 + np.r_[0.0, np.cumsum(coef2)]
            )  # index i <-> kappa = i + 1

        masses += draw[kappas - 1]

    return (masses / mc_n_draws - kappas) / n


def bottom_up_coefficients(signal, merged_trees):
    """Compute the bottom-up Haar coefficients of a signal, given the merged tree."""
    n = signal.size
    prefix = np.r_[0.0, np.cumsum(signal)]
    coefs = [prefix[-1] / np.sqrt(n)]
    for node in reversed(merged_trees):
        l, r = node["left"], node["right"]
        wl, wr = l["end"] - l["start"], r["end"] - r["start"]
        left_mean = _interval_mean(prefix, l["start"], l["end"])
        right_mean = _interval_mean(prefix, r["start"], r["end"])
        coefs.append(np.sqrt(wl * wr / (wl + wr)) * (left_mean - right_mean))
    return np.asarray(coefs)


def _fit_at(merged_trees: list[dict], global_mean: float, n: int, i: int) -> np.ndarray:
    """Fit that keeps the first i splits (root-first), i.e. i + 1 coefficients."""
    fit = np.full(n, global_mean)
    for node in reversed(merged_trees[n - 1 - i :]):
        for child in (node["left"], node["right"]):
            fit[child["start"] : child["end"]] = child["mean"]
    return fit


def bottom_up_selection(
    y: np.ndarray,
    tree_data: tuple,
    *,
    target: np.ndarray,
    rng: np.random.Generator,
    criterion: str = "cp",
    max_df_fraction: float = 0.5,
    restrict_cp: bool = False,
) -> BottomUpSelection:
    """Select bottom-up model size using CV and mirror-adjusted Cp/GCV."""
    if criterion not in ("cp", "gcv", "cv"):
        raise ValueError("criterion must be 'cp', 'gcv' or 'cv'")
    y = np.asarray(y, dtype=float).reshape(-1)

    n = y.size
    if n < 2:
        raise ValueError("y must contain at least two observations")

    target = np.asarray(target, dtype=float).reshape(-1)
    if target.size != n:
        raise ValueError("target and y must have the same length")

    root, merged_trees, global_mean = tree_data
    kappas = np.arange(1, n)
    coefs_y = bottom_up_coefficients(y, merged_trees)  # coef against noisy signal
    coefs_truth = bottom_up_coefficients(
        target, merged_trees
    )  # coef against true signal
    sse_on_training = compute_mse_against_target(
        coefficients=coefs_y, target=coefs_y, normalize=False
    )[: n - 1]
    sse_on_true = compute_mse_against_target(
        coefficients=coefs_y, target=coefs_truth, normalize=True
    )[: n - 1]
    sse_on_oracle = oracle_pe(
        coefs_y, coefs_truth, parents=bottom_up_parents(merged_trees)
    )[: n - 1]

    mirror = mirror_correction(
        y, gamma=None, kappas=kappas, rng=rng, method="f2c", mc_n_draws=20
    )
    nu = kappas + mirror * n
    cpk, gcvnu, cpnu = compute_information_criteria(sse_on_training, kappas, nu, n)
    nleaveout = max(1, n // 2)
    cv_half = _bottom_up_cv(y, merged_trees, nleaveout)
    cv_refit = bottom_up_cv_refit(y)

    # The hierarchy is a complete binary tree, expanded in root-first order.
    admissible = nu < max_df_fraction * n  # df cap (always for GCV, optional for Cp)

    def argmin_admissible(curve: np.ndarray) -> int:
        if not admissible.any():
            return 0
        return int(np.argmin(np.where(admissible, curve, np.inf)))

    # Cp has no singularity at nu -> n, and the cap forbids dense models (> half
    # of the coefficients): opt-in only. GCV needs the cap (denominator -> 0).
    i_cp = argmin_admissible(cpnu) if restrict_cp else int(np.argmin(cpnu))
    i_gcv = argmin_admissible(gcvnu)
    i_cv_half = int(np.argmin(cv_half))  # CV does not use nu: no df cap
    i_cv_refit = int(np.argmin(cv_refit))
    i_sel = {"cp": i_cp, "gcv": i_gcv, "cv_half": i_cv_half, "cv_refit": i_cv_refit}[
        criterion
    ]
    selected_fit = _fit_at(merged_trees, global_mean, n, i_sel)
    selected_size = int(kappas[i_sel])

    return BottomUpSelection(
        sizes=kappas,
        prediction_error=sse_on_true,
        sse_on_oracle=sse_on_oracle,
        mirror_correction=mirror,
        nu=nu,
        cpk=cpk,
        gcvnu=gcvnu,
        cpnu=cpnu,
        cv_half=cv_half,
        cv_refit=cv_refit,
        i_cp=i_cp,
        i_gcv=i_gcv,
        i_cv_half=i_cv_half,
        i_cv_refit=i_cv_refit,
        selected_size=selected_size,
        selected_fit=selected_fit,
    )


def _maxplus(
    a: np.ndarray, b: np.ndarray, kmax: int, want_take: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """c[k] = max_{i+j=k} a[i] + b[j], tronqué à la longueur kmax + 1.

    Si ``want_take``, renvoie aussi ``take[k]`` = nombre de nœuds pris dans
    ``b`` (c'est ce qu'il faut pour le backtracking).
    """
    swapped = len(a) > len(b)  # on boucle sur la table la plus courte
    short, long_ = (b, a) if swapped else (a, b)
    size = min(len(a) + len(b) - 1, kmax + 1)
    out = np.full(size, -np.inf)
    take = np.zeros(size, dtype=np.int32) if want_take else None

    for i, value in enumerate(short):
        if i >= size:
            break
        m = min(len(long_), size - i)
        candidate = long_[:m] + value
        segment = out[i : i + m]
        better = candidate > segment
        np.copyto(segment, candidate, where=better)
        if want_take:
            # i indexe b si swapped, sinon b est la table « longue » (indice j)
            taken = i if swapped else np.arange(m, dtype=np.int32)
            np.copyto(take[i : i + m], taken, where=better)

    return (out, take) if want_take else out


def _solve(
    weights: np.ndarray, parents: np.ndarray, kmax: int | None, keep_choices: bool
):
    """Résout le DP sur une forêt (``parents[j] < 0`` pour une racine)."""
    weights = np.asarray(weights, dtype=float).reshape(-1)
    parents = np.asarray(parents, dtype=int).reshape(-1)
    if weights.size != parents.size:
        raise ValueError("weights and parents must have the same length")
    m = weights.size
    K = m if kmax is None else max(0, min(int(kmax), m))

    children: list[list[int]] = [[] for _ in range(m)]
    roots: list[int] = []
    for j, p in enumerate(parents):
        (roots if p < 0 else children[p]).append(j)

    order, stack = [], list(roots)  # préordre : parents avant enfants
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(children[v])
    if len(order) != m:
        raise ValueError("parents does not describe a forest (cycle or bad index)")

    def combine(kids, tables):
        """Fusionne les tables des enfants ; renvoie (table, choix par enfant)."""
        conv, choices = np.zeros(1), []
        for c in kids:
            if keep_choices:
                conv, take = _maxplus(conv, tables.pop(c), K, True)
                choices.append(take)
            else:
                conv = _maxplus(conv, tables.pop(c), K)
        return conv, choices

    tables: dict[int, np.ndarray] = {}
    node_choices: dict[int, list[np.ndarray]] = {}
    for v in reversed(order):  # enfants avant parents
        conv, node_choices[v] = combine(children[v], tables)
        tables[v] = np.r_[0.0, weights[v] + conv][: K + 1]  # v inclus + k-1 dessous

    top, root_choices = combine(roots, tables)  # racine virtuelle
    return top, order, children, roots, node_choices, root_choices, K


def best_subtree_gains(
    gain: np.ndarray, parents: np.ndarray, kmax: int | None = None
) -> np.ndarray:
    """Gain total maximal d'un sous-arbre enraciné de chaque taille.

    L'indice ``i`` de la sortie correspond à la taille ``kappa = i + 1``.
    """
    return _solve(gain, parents, kmax, keep_choices=False)[0][1:]


def best_subtrees(
    gain: np.ndarray, parents: np.ndarray, kmax: int | None = None
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Comme `best_subtree_gains`, plus les indices des nœuds de chaque sous-arbre."""
    top, order, children, roots, node_choices, root_choices, K = _solve(
        gain, parents, kmax, keep_choices=True
    )
    m = len(order)
    # alloc[v, s] = nombre de nœuds donnés au sous-arbre de v pour la taille s + 1
    alloc = np.zeros((m, K), dtype=np.int32)

    def distribute(remaining, kids, choices):
        for child, take in zip(reversed(kids), reversed(choices)):
            used = take[remaining]
            alloc[child] = used
            remaining = remaining - used

    distribute(np.arange(1, K + 1), roots, root_choices)
    for v in order:  # parents avant enfants
        # v consomme 1 nœud s'il est sélectionné ; le reste va à ses enfants
        distribute(np.maximum(alloc[v] - 1, 0), children[v], node_choices[v])

    selected = np.ascontiguousarray((alloc > 0).T)
    return top[1:], [np.flatnonzero(row) for row in selected]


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
