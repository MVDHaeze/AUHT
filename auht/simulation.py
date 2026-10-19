"""Simulation and plotting workflow for AUHT tree denoising."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .BottomUp.build_tree import build_bottom_up_tree
from .Generic.grid import make_grid, staircase
from .Generic.metrics import snr_db
from .TopDown.selection import (
    cv_sparse_selection,
    max_mass_subtree,
    mirror_correction,
    sample_prediction_error,
)
from .BottomUp.selection import (
    bottom_up_selection,
    BottomUpSelection,
)
from .Generic.threshold import min_gcv_soft
from .transform import fauht1d, fauht1d_from_refinement, iauht1d


@dataclass
class Result:
    x: np.ndarray
    mu: np.ndarray
    y: np.ndarray
    thresholded: np.ndarray
    inverse_coefficients: np.ndarray
    splits: np.ndarray
    tree: np.ndarray
    sizes: np.ndarray
    prediction_error: np.ndarray
    oracle_prediction_error: np.ndarray
    mirror_prediction_error: np.ndarray
    cpk: np.ndarray
    nu: np.ndarray
    gcvnu: np.ndarray
    cpnu: np.ndarray
    cv_hhalf: np.ndarray
    istar: int
    i_cp: int
    parents: np.ndarray
    selected_subtree: np.ndarray
    snr_input: float
    snr_thresholded: float
    snr_tree: float
    method: str = "top_down"
    selected_size: int | None = None
    bottom_up_selection: BottomUpSelection | None = None


def generate_signal(
    samplesize: int = 3000,
    seed: int = 0,
    knotsize: int = 17,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rng is None:
        rng = np.random.default_rng(seed)
    x = make_grid(samplesize)
    knots = np.sort(rng.random(knotsize))
    values = np.arange(1, knotsize + 1, dtype=float)
    mu = staircase(
        x, knots, values
    )  # step function with knots and values, mu = f(x) = sum_{i=1}^{knotsize} values[i] * 1_{x >= knots[i]}
    mu = mu - 2 * np.floor(
        mu / 2
    )  # make the function periodic with period 2, mu = f(x) mod 2, pq pas mu % 2?
    y = mu + rng.standard_normal(samplesize)
    return x, mu, y


def run(
    samplesize: int = 3000,
    gamma: float = 2.0,
    seed: int = 0,
    diagnostics: bool = True,
    knotsize: int = 17,
    method: str = "top_down",
    q: float = 1.0,
    contrast_merged: str = "highest",
    mirror_repetitions: int = 1,
) -> Result:
    """Run top-down or bottom-up AUHT model selection.

    ``diagnostics=False`` skips oracle prediction error and cross-validation;
    the top-down path also skips construction of the dense transform matrix.
    """

    rng = np.random.default_rng(seed)
    x, mu, y = generate_signal(samplesize, seed, knotsize, rng=rng)
    if method == "bottom_up":
        selection = bottom_up_selection(
            y,
            build_bottom_up_tree,
            target=mu if diagnostics else None,
            q=q,
            contrast_merged=contrast_merged,
            cross_validate=diagnostics,
            mirror_repetitions=mirror_repetitions,
            rng=rng,
        )
        oracle_prediction_error = selection.oracle_prediction_error
        istar = (
            int(np.argmin(oracle_prediction_error))
            if diagnostics
            else int(np.argmin(selection.prediction_error))
        )
        selected_fit = selection.selected_fit
        return Result(
            x=x,
            mu=mu,
            y=y,
            thresholded=selected_fit,
            inverse_coefficients=np.empty(0),
            splits=np.empty(0, dtype=int),
            tree=selected_fit,
            sizes=selection.sizes,
            prediction_error=selection.prediction_error,
            oracle_prediction_error=oracle_prediction_error,
            mirror_prediction_error=selection.cpnu,
            cpk=selection.cpk,
            nu=selection.nu,
            gcvnu=selection.gcvnu,
            cpnu=selection.cpnu,
            cv_hhalf=selection.cv,
            istar=istar,
            i_cp=selection.i_cp,
            parents=np.empty(0, dtype=int),
            selected_subtree=np.empty(0, dtype=int),
            snr_input=snr_db(mu, y - mu),
            snr_thresholded=snr_db(mu, selected_fit - mu),
            snr_tree=snr_db(mu, selected_fit - mu),
            method=method,
            selected_size=selection.selected_size,
            bottom_up_selection=selection,
        )
    if method != "top_down":
        raise ValueError("method must be either 'top_down' or 'bottom_up'")

    coefficients, splits, parents, scales = fauht1d(x, y, gamma, return_scales=True)
    scales[scales < np.finfo(float).eps] = 1.0
    normalized = coefficients / scales
    normalized_thresholded, _ = min_gcv_soft(normalized)
    thresholded = iauht1d(
        x, normalized_thresholded * scales, splits
    )  # soft thresholded signal
    # tree
    sizes = np.arange(1, samplesize)
    _, subtrees = max_mass_subtree(normalized**2, parents, samplesize - 1)
    # model selecition criteria
    prediction_error = sample_prediction_error(subtrees, normalized, normalized)
    mirror = mirror_correction(
        x, gamma, sizes, rng
    )  # correct the df to account for the information spent to locate the split positions
    sse = prediction_error * samplesize
    cpk = sse / samplesize + 2 * sizes / samplesize - 1
    nu = sizes + mirror * samplesize  # adjusted df = model size + mirror correction
    gcvnu = (sse / samplesize) / (1 - nu / samplesize) ** 2
    cpnu = sse / samplesize + 2 * nu / samplesize - 1
    istar = int(
        np.argmin(prediction_error)
    )  # best size (minimizing PE compared to oracle)
    i_cp = int(np.argmin(cpnu))  # best model selection using Mallows Cp
    selected_coefficients = np.zeros_like(coefficients)
    selected_coefficients[subtrees[i_cp]] = coefficients[subtrees[i_cp]]
    tree = iauht1d(x, selected_coefficients, splits)  # hard thresholded tree

    if diagnostics:
        transform = fauht1d_from_refinement(x, np.eye(samplesize), splits)
        signal_coefficients = fauht1d_from_refinement(x, mu, splits) / scales  # oracle
        _, oracle_subtrees = max_mass_subtree(
            signal_coefficients**2, parents, samplesize - 1
        )
        oracle_prediction_error = sample_prediction_error(
            oracle_subtrees, normalized, signal_coefficients
        )
        cv_hhalf = cv_sparse_selection(  # k-fold cross validation with half of the samples left out
            y, transform / scales[:, None], subtrees, max(1, samplesize // 2)
        )
        cv_hhalf = (
            cv_hhalf - cv_hhalf[istar] + prediction_error[istar]
        )  # recalibrate the CV curve for comparison
    else:
        oracle_prediction_error = np.full(sizes.shape, np.nan)
        cv_hhalf = np.full(sizes.shape, np.nan)

    return Result(
        x=x,
        mu=mu,
        y=y,
        thresholded=thresholded,
        inverse_coefficients=normalized_thresholded * scales,
        splits=splits,
        tree=tree,
        sizes=sizes,
        prediction_error=prediction_error,
        oracle_prediction_error=oracle_prediction_error,
        mirror_prediction_error=cpnu,
        cpk=cpk,
        nu=nu,
        gcvnu=gcvnu,
        cpnu=cpnu,
        cv_hhalf=cv_hhalf,
        istar=istar,
        i_cp=i_cp,
        parents=parents,
        selected_subtree=subtrees[i_cp],
        snr_input=snr_db(mu, y - mu),
        snr_thresholded=snr_db(mu, thresholded - mu),
        snr_tree=snr_db(mu, tree - mu),
        method=method,
        selected_size=int(len(subtrees[i_cp])),
    )
