"""Signal-quality metrics."""

from __future__ import annotations

import numpy as np


def snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    """Compute signal-to-noise ratio in decibels."""
    return 10.0 * np.log10(np.var(signal) / np.var(noise))
