"""Tree selection, prediction error, cross-validation, and mirror correction."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from .transform import bottom_up_sse_trace, fauht1d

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
            left_node, right_node = node["left"], node["right"]
            right_start, right_end = right_node["start"], right_node["end"]
            left_mean = (prefix[left_node["end"]] - prefix[left_node["start"]]) / (
                left_node["end"] - left_node["start"]
            )
            right_mean = (prefix[right_end] - prefix[right_start]) / (
                right_end - right_start
            )
            left_indices = held_out[
                np.searchsorted(
                    held_out, left_node["start"], side="left"
                ) : np.searchsorted(held_out, left_node["end"], side="left")
            ]
            right_indices = held_out[
                np.searchsorted(held_out, right_start, side="left") : np.searchsorted(
                    held_out, right_end, side="left"
                )
            ]

            if left_indices.size:
                old = prediction[left_indices] - y[left_indices]
                new = left_mean - y[left_indices]
                fold_error += float(new @ new - old @ old)
                prediction[left_indices] = left_mean
            if right_indices.size:
                old = prediction[right_indices] - y[right_indices]
                new = right_mean - y[right_indices]
                fold_error += float(new @ new - old @ old)
                prediction[right_indices] = right_mean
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
        residual_sse = np.r_[
            np.sum((noise - global_mean) ** 2),
            list(bottom_up_sse_trace(merged_trees, global_mean, noise)),
        ][: sample_size - 1]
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
    residual_sse = np.r_[
        np.sum((y - global_mean) ** 2),
        list(bottom_up_sse_trace(merged_trees, global_mean, y)),
    ][: n - 1]
    prediction_error = residual_sse / n
    if target is None:
        oracle_prediction_error = np.full(sizes.shape, np.nan)
    else:
        oracle_residual_sse = np.r_[
            np.sum((np.full(n, global_mean) - target) ** 2),
            list(bottom_up_sse_trace(merged_trees, global_mean, target)),
        ][: n - 1]
        oracle_prediction_error = oracle_residual_sse / n

    rng = np.random.default_rng() if rng is None else rng
    mirror = bottom_up_mirror_correction(
        n,
        tree_builder,
        q=q,
        contrast_merged=contrast_merged,
        repetitions=mirror_repetitions,
        rng=rng,
    )
    nu = sizes + mirror * n
    cpk = residual_sse / n + 2 * sizes / n - 1
    cpnu = residual_sse / n + 2 * nu / n - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        gcvnu = prediction_error / (1 - nu / n) ** 2

    if cross_validate:
        assert nleaveout is not None
        cv = _bottom_up_cv(y, merged_trees, nleaveout)
    else:
        cv = np.full(n - 1, np.nan)

    # The hierarchy is a complete binary tree, expanded in root-first order.
    i_cp = int(np.argmin(cpnu))
    i_gcv = int(np.argmin(gcvnu))
    i_cv = None if not cross_validate else int(np.argmin(cv))
    selected_fit = np.full(n, global_mean)
    for node in reversed(merged_trees[n - 1 - i_cp :]):
        left, right = node["left"], node["right"]
        selected_fit[left["start"] : left["end"]] = left["mean"]
        selected_fit[right["start"] : right["end"]] = right["mean"]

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
