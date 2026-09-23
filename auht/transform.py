"""Forward and inverse Adaptive Unbalanced Haar transforms."""

from __future__ import annotations

import numpy as np

from .grid import init_moments


def _as_rows(values: np.ndarray) -> tuple[np.ndarray, bool]:
    values = np.asarray(values, dtype=float)
    transposed = values.ndim == 1
    if transposed:
        values = values[:, None]
    return values, transposed


def fauht1d(
    x: np.ndarray, y: np.ndarray, gamma: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the forward adaptive unbalanced Haar transform."""
    x = np.asarray(x, dtype=float).reshape(-1)
    y_rows, was_vector = _as_rows(y)
    n = x.size
    if y_rows.shape[0] != n:
        y_rows = y_rows.T
    moments = init_moments(x)
    moments[[0, -1]] *= 2.0
    coefficients = np.zeros((n, y_rows.shape[1]), dtype=float)
    coefficients[0] = moments @ y_rows / moments.sum()

    intervals = [0, n]
    interval_coefficients = [0]
    split_positions = np.empty(n, dtype=int)
    split_positions[0] = 0
    parents = np.full(n, -1, dtype=int)
    k = 1
    while k < n:
        new_intervals = [intervals[0]]
        new_interval_coefficients: list[int] = []
        for interval_index in range(len(intervals) - 1):
            left, right = intervals[interval_index : interval_index + 2]
            length = right - left
            if length > 1:
                indices = np.arange(left, right)
                contrasts = np.zeros((length - 1, length), dtype=float)
                for split in range(1, length):
                    left_mass = moments[indices[:split]].sum()
                    right_mass = moments[indices[split:]].sum()
                    contrasts[split - 1, :split] = -moments[indices[:split]] / left_mass
                    contrasts[split - 1, split:] = moments[indices[split:]] / right_mass
                contrast_values = contrasts @ y_rows[indices]
                contrast_norms = np.sqrt(np.sum(contrasts * contrasts, axis=1))
                scores = np.max(
                    np.abs(contrast_values) / contrast_norms[:, None] ** gamma,
                    axis=1,
                )
                split_offset = int(np.argmax(scores))
                split_position = left + split_offset + 1
                coefficients[k] = contrast_values[split_offset]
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
    return coefficients[:, 0] if was_vector else coefficients, split_positions, parents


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
        interval_index = max(i for i in range(len(intervals) - 1) if intervals[i] < split)
        intervals.insert(interval_index + 1, split)
        left = slice(intervals[interval_index], intervals[interval_index + 1])
        right = slice(intervals[interval_index + 1], intervals[interval_index + 2])
        left_mass = moments[left].sum()
        right_mass = moments[right].sum()
        coefficients[k] = (moments[right] @ y_rows[right]) / right_mass - (
            moments[left] @ y_rows[left]
        ) / left_mass
    return coefficients[:, 0] if was_vector else coefficients


def iauht1d(x: np.ndarray, coefficients: np.ndarray, split_positions: np.ndarray) -> np.ndarray:
    """Reconstruct a signal from adaptive unbalanced Haar coefficients."""
    x = np.asarray(x, dtype=float).reshape(-1)
    coeff_rows, was_vector = _as_rows(coefficients)
    n = x.size
    moments = init_moments(x)
    moments[[0, -1]] *= 2.0
    result = np.ones((n, coeff_rows.shape[1])) * coeff_rows[0]
    intervals = [0, n]
    for k in range(1, n):
        split = int(split_positions[k])
        interval_index = max(i for i in range(len(intervals) - 1) if intervals[i] < split)
        intervals.insert(interval_index + 1, split)
        left = slice(intervals[interval_index], intervals[interval_index + 1])
        right = slice(intervals[interval_index + 1], intervals[interval_index + 2])
        left_mass = moments[left].sum()
        right_mass = moments[right].sum()
        fraction = right_mass / (left_mass + right_mass)
        result[left] -= fraction * coeff_rows[k]
        result[right] += (1.0 - fraction) * coeff_rows[k]
    return result[:, 0] if was_vector else result
