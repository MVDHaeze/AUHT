"""Forward and inverse Adaptive Unbalanced Haar transforms."""

from __future__ import annotations

from bisect import bisect_left

import numpy as np

from .Generic.signal import init_moments


def _as_rows(values: np.ndarray) -> tuple[np.ndarray, bool]:
    values = np.asarray(values, dtype=float)
    transposed = values.ndim == 1
    if transposed:
        values = values[:, None]
    return values, transposed


def fauht1d(
    x: np.ndarray, y: np.ndarray, gamma: float = 1.0, return_scales: bool = False
):
    """Compute the forward adaptive unbalanced Haar transform.

    With ``return_scales`` a fourth value is returned: the Euclidean norm of
    every coefficient's analysis vector, i.e. ``sqrt(diag(T @ T.T))``.
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    y_rows, was_vector = _as_rows(y)
    n = x.size
    if y_rows.shape[0] != n:
        y_rows = y_rows.T
    moments = init_moments(x)  # the weights for the grid points
    moments[
        [0, -1]
    ] *= 2.0  # Double the first and last points to account for the half-length intervals at the boundaries.
    coefficients = np.zeros(
        (n, y_rows.shape[1]), dtype=float
    )  # Initialize the coefficients array to store the transform coefficients for each level of the transform.
    coefficients[0] = (
        moments @ y_rows / moments.sum()
    )  # Compute the first coefficient as the weighted average of y_rows using the moments. (global mean), coefficient[0] = a * y_rows
    scales = np.ones(n)  # Initialize the scales array to store the norms.
    scales[0] = np.sqrt(np.sum(moments**2)) / moments.sum()  # = norme ║a║ (║ : alt+186)

    intervals = [0, n]
    interval_coefficients = [0]
    split_positions = np.empty(n, dtype=int)
    split_positions[0] = 0
    parents = np.full(n, -1, dtype=int)
    k = 1
    while k < n:
        new_intervals = [intervals[0]]
        new_interval_coefficients: list[int] = []
        for interval_index in range(
            len(intervals) - 1
        ):  # split [left, right) into [left, split) and [split, right)
            left, right = intervals[interval_index : interval_index + 2]
            length = right - left
            if length > 1:
                # O(length) split search via prefix/suffix sums (was O(length^2))
                m = moments[left:right]
                weighted = m[:, None] * y_rows[left:right]
                left_mass = np.cumsum(m)[:-1]
                right_mass = np.cumsum(m[::-1])[::-1][1:]
                left_sum = np.cumsum(weighted, axis=0)[:-1]
                right_sum = np.cumsum(weighted[::-1], axis=0)[::-1][1:]
                contrast_values = (
                    right_sum / right_mass[:, None] - left_sum / left_mass[:, None]
                )  # contrast(for sub s) = wieghted mean from right side - weighted mean from left side
                m2 = m * m
                contrast_norms = np.sqrt(
                    np.cumsum(m2)[:-1] / left_mass**2
                    + np.cumsum(m2[::-1])[::-1][1:] / right_mass**2
                )
                scores = np.max(
                    np.abs(contrast_values) / contrast_norms[:, None] ** gamma,
                    axis=1,
                )  # what will be used to determine the best split position, gamma make the tradeoff between contrast and norm
                split_offset = int(np.argmax(scores))
                split_position = left + split_offset + 1
                coefficients[k] = contrast_values[split_offset]
                scales[k] = contrast_norms[split_offset]
                split_positions[k] = split_position
                parents[k] = interval_coefficients[interval_index]
                new_intervals.extend([split_position, right])
                new_interval_coefficients.extend([k, k])
                k += 1
            else:
                new_interval_coefficients.append(interval_coefficients[interval_index])
                new_intervals.append(right)
        intervals = new_intervals
        interval_coefficients = new_interval_coefficients
    out = coefficients[:, 0] if was_vector else coefficients

    if return_scales:
        return out, split_positions, parents, scales
    return out, split_positions, parents


# recompute contrast values and norms based on split_positionns from fauht (skip the search)
def fauht1d_from_refinement(
    x: np.ndarray, y: np.ndarray, split_positions: np.ndarray
) -> np.ndarray:
    """Compute transform coefficients for a supplied split order."""
    x = np.asarray(x, dtype=float).reshape(-1)
    y_rows, was_vector = _as_rows(y)
    n = x.size
    if y_rows.shape[0] != n:
        y_rows = y_rows.T
    moments = init_moments(x)
    moments[[0, -1]] *= 2.0
    coefficients = np.ones((n, y_rows.shape[1])) * y_rows[0]
    coefficients[0] = moments @ y_rows / moments.sum()
    intervals = [0, n]
    for k in range(1, n):
        split = int(split_positions[k])
        interval_index = bisect_left(intervals, split) - 1
        intervals.insert(interval_index + 1, split)
        left = slice(intervals[interval_index], intervals[interval_index + 1])
        right = slice(intervals[interval_index + 1], intervals[interval_index + 2])
        left_mass = moments[left].sum()
        right_mass = moments[right].sum()
        coefficients[k] = (moments[right] @ y_rows[right]) / right_mass - (
            moments[left] @ y_rows[left]
        ) / left_mass
    return coefficients[:, 0] if was_vector else coefficients


def iauht1d(
    x: np.ndarray, coefficients: np.ndarray, split_positions: np.ndarray
) -> np.ndarray:
    """Reconstruct a signal from adaptive unbalanced Haar coefficients."""
    x = np.asarray(x, dtype=float).reshape(-1)
    coeff_rows, was_vector = _as_rows(coefficients)
    n = x.size
    moments = init_moments(x)
    moments[[0, -1]] *= 2.0
    result = np.ones((n, coeff_rows.shape[1])) * coeff_rows[0]  # coef[0] = gloal mean
    intervals = [0, n]
    for k in range(1, n):
        split = int(split_positions[k])
        interval_index = bisect_left(intervals, split) - 1
        intervals.insert(interval_index + 1, split)
        left = slice(intervals[interval_index], intervals[interval_index + 1])
        right = slice(intervals[interval_index + 1], intervals[interval_index + 2])
        left_mass = moments[left].sum()
        right_mass = moments[right].sum()
        fraction = right_mass / (left_mass + right_mass)
        result[left] -= fraction * coeff_rows[k]
        result[right] += (1.0 - fraction) * coeff_rows[k]
    return result[:, 0] if was_vector else result


def iauht1d_sse_trace(
    x: np.ndarray,
    coefficients: np.ndarray,
    split_positions: np.ndarray,
    target: np.ndarray,
    max_steps: int | None = None,
):
    """Yield the SSE of the top-down reconstruction against the target after
    each additional coefficient (in split order) is applied, one value per
    step
    """
    x = np.asarray(x, dtype=float).reshape(-1)
    coeff_rows, _ = _as_rows(coefficients)
    target_rows, _ = _as_rows(target)
    n = x.size
    moments = init_moments(x)
    moments[[0, -1]] *= 2.0
    result = np.ones((n, coeff_rows.shape[1])) * coeff_rows[0]
    sse = np.sum((result - target_rows) ** 2)
    intervals = [0, n]
    max_steps = n - 1 if max_steps is None else min(max_steps, n - 1)
    for k in range(1, max_steps + 1):
        split = int(split_positions[k])
        interval_index = bisect_left(intervals, split) - 1
        intervals.insert(interval_index + 1, split)
        left = slice(intervals[interval_index], intervals[interval_index + 1])
        right = slice(intervals[interval_index + 1], intervals[interval_index + 2])
        left_mass = moments[left].sum()
        right_mass = moments[right].sum()
        fraction = right_mass / (left_mass + right_mass)

        sse -= np.sum((result[left] - target_rows[left]) ** 2)
        sse -= np.sum((result[right] - target_rows[right]) ** 2)
        result[left] -= fraction * coeff_rows[k]
        result[right] += (1.0 - fraction) * coeff_rows[k]
        sse += np.sum((result[left] - target_rows[left]) ** 2)
        sse += np.sum((result[right] - target_rows[right]) ** 2)

        yield float(sse)


def bottom_up_sse_trace(merged_trees, global_mean, target, max_steps=None):
    """Yield the SSE of the bottom-up reconstruction against the target as
    each merge is run through root-first, one value per step.
    """
    target = np.asarray(target, dtype=float).reshape(-1)
    n = target.size
    signal = np.full(n, global_mean, dtype=float)
    sse = np.sum((signal - target) ** 2)
    max_steps = (
        len(merged_trees) if max_steps is None else min(max_steps, len(merged_trees))
    )
    for step, node in enumerate(reversed(merged_trees), start=1):
        if step > max_steps:
            break
        left_node, right_node = node["left"], node["right"]
        left = slice(left_node["start"], left_node["end"])
        right = slice(right_node["start"], right_node["end"])

        sse -= np.sum((signal[left] - target[left]) ** 2)
        sse -= np.sum((signal[right] - target[right]) ** 2)
        signal[left] = left_node["mean"]
        signal[right] = right_node["mean"]
        sse += np.sum((signal[left] - target[left]) ** 2)
        sse += np.sum((signal[right] - target[right]) ** 2)

        yield float(sse)
