from dataclasses import dataclass

import numpy as np
import time
from .signal import generate_signal
from .build_tree import build_bottom_up_tree
from .utils.utils import compute_snr_db, compute_information_criteria
from .selection import (
    bottom_up_selection,
    BottomUpSelection,
)
from .selection2 import (
    cv_sparse_selection,
    max_mass_subtree,
    mirror_correction,
    sample_prediction_error,
)
from .threshold import min_gcv_soft
from .transform import fauht1d, fauht1d_from_refinement, iauht1d


# Result as a dataclass to store the various values and metrics computed during the simulation (for access and manipulation in the notebook)
@dataclass
class Result:
    x: np.ndarray  # the input signal
    mu: np.ndarray  # the true underlying signal
    y: np.ndarray  # the observed signal (input signal with noise)
    samplesize: int  # the size of the sample simulated :)
    thresholded: np.ndarray  # the thresholded signal after applying the AUHT method
    inverse_coefficients: np.ndarray  # the inverse coefficients of the AUHT transform
    splits: np.ndarray  # the indices of the splits in the signal
    tree: np.ndarray  # the constructed tree
    sizes: np.ndarray  # the sizes of the nodes in the tree
    prediction_error: np.ndarray  # the prediction error for each node
    oracle_prediction_error: np.ndarray  # the oracle prediction error
    mirror_prediction_error: np.ndarray  # the mirror prediction error
    cpk: np.ndarray  # the mallows' Cp statistic for each node
    nu: np.ndarray  # the degrees of freedom for each node
    gcvnu: (
        np.ndarray
    )  # the generalized cross-validation degrees of freedom for each node
    cpnu: np.ndarray  # the cross-validation degrees of freedom for each node
    cv_hhalf: (
        np.ndarray
    )  # the cross-validation half-sample degrees of freedom for each node
    i_star: int  # the index of the selected node based on the prediction error
    i_cp: int  # the index of the selected node based on the mallows' Cp statistic
    parents: np.ndarray  # the parent indices of the nodes in the tree
    selected_subtree: np.ndarray  # the indices of the selected subtree
    snr_input: float  # the signal-to-noise ratio of the input signal
    snr_thresholded: float  # the signal-to-noise ratio of the thresholded signal
    snr_tree: float  # the signal-to-noise ratio of the tree signal
    method: str  # the method used for the simulation
    contrast_merged: str  # highest or lowest
    selected_size: int | None = None  # the size of the selected node
    bottom_up_selection: BottomUpSelection | None = None  #


def run(
    samplesize: int = 3000,
    gamma: float = 2.0,
    seed: int = 0,
    diagnostics: bool = True,
    steps: int = 17,
    q: float = 1.0,
    contrast_merged: str = "lowest",
    mirror_repetitions: int = 1,
    method: str = "f2c",
    noise: str = "gaussian",
) -> Result:
    """Run top-down or bottom-up AUHT model selection."""
    if method not in ("f2c", "c2f"):
        raise ValueError("method should be 'f2c' or 'c2f'")
    if method == "f2c" and contrast_merged not in ("lowest", "highest"):
        raise ValueError("merging criteria for f2c should be 'highest' or 'lowest'")

    print(
        f"Running {method} AUHT denoising with samplesize={samplesize}, "
        f"gamma={gamma}, steps={steps}, seed={seed}",
        flush=True,
    )
    start_time = time.perf_counter()

    rng = np.random.default_rng(seed)
    x, mu, y = generate_signal(samplesize, seed, steps, rng=rng, noise=noise)
    base = dict(x=x, mu=mu, y=y, samplesize=samplesize, method=method)

    if method == "f2c":
        result = _run_f2c(
            **base,
            q=q,
            contrast_merged=contrast_merged,
            mirror_repetitions=mirror_repetitions,
            diagnostics=diagnostics,
            rng=rng,
        )
    else:
        result = _run_c2f(**base, gamma=gamma, diagnostics=diagnostics, rng=rng)

    print(f"Execution time: {time.perf_counter() - start_time:.3f} seconds", flush=True)
    return result


def _run_f2c(
    *,
    x,
    mu,
    y,
    samplesize,
    method,
    q,
    contrast_merged,
    mirror_repetitions,
    diagnostics,
    rng,
) -> Result:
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
    i_star = int(
        np.argmin(
            oracle_prediction_error if diagnostics else selection.prediction_error
        )
    )
    selected_fit = selection.selected_fit

    return _make_result(
        x=x,
        mu=mu,
        y=y,
        samplesize=samplesize,
        method=method,
        thresholded=selected_fit,
        tree=selected_fit,
        sizes=selection.sizes,
        prediction_error=selection.prediction_error,
        oracle_prediction_error=oracle_prediction_error,
        cpk=selection.cpk,
        nu=selection.nu,
        gcvnu=selection.gcvnu,
        cpnu=selection.cpnu,
        cv_hhalf=selection.cv,
        i_star=i_star,
        i_cp=selection.i_cp,
        selected_size=selection.selected_size,
        bottom_up_selection=selection,
        contrast_merged=contrast_merged,
    )


def _run_c2f(
    *,
    x,
    mu,
    y,
    samplesize,
    method,
    gamma,
    diagnostics,
    rng,
) -> Result:
    coefficients, splits, parents, scales = fauht1d(x, y, gamma, return_scales=True)
    scales[scales < np.finfo(float).eps] = 1.0
    normalized = coefficients / scales
    normalized_thresholded, _ = min_gcv_soft(normalized)
    thresholded = iauht1d(x, normalized_thresholded * scales, splits)

    sizes = np.arange(1, samplesize)
    _, subtrees = max_mass_subtree(normalized**2, parents, samplesize - 1)

    # model selection criteria
    training_error = sample_prediction_error(subtrees, normalized, normalized)
    signal_coefficients = fauht1d_from_refinement(x, mu, splits) / scales
    prediction_error = sample_prediction_error(
        subtrees, normalized, signal_coefficients
    )

    # correct the df for the information spent locating the split positions
    mirror = mirror_correction(x, gamma, sizes, rng)
    nu = sizes + mirror * samplesize
    cpk, gcvnu, cpnu = compute_information_criteria(
        training_error, sizes, nu, samplesize
    )

    i_star = int(np.argmin(prediction_error))  # minimizes the true prediction error
    i_cp = int(np.argmin(cpnu))  # Mallows Cp selection

    selected_coefficients = np.zeros_like(coefficients)
    selected_coefficients[subtrees[i_cp]] = coefficients[subtrees[i_cp]]
    tree = iauht1d(x, selected_coefficients, splits)

    if diagnostics:
        transform = fauht1d_from_refinement(x, np.eye(samplesize), splits)
        _, oracle_subtrees = max_mass_subtree(
            signal_coefficients**2, parents, samplesize - 1
        )
        oracle_prediction_error = sample_prediction_error(
            oracle_subtrees, normalized, signal_coefficients
        )
        cv_hhalf = cv_sparse_selection(
            y, transform / scales[:, None], subtrees, max(1, samplesize // 2)
        )
        # recalibrate the CV curve for comparison
        cv_hhalf = cv_hhalf - cv_hhalf[i_star] + prediction_error[i_star]
    else:
        oracle_prediction_error = np.full(sizes.shape, np.nan)
        cv_hhalf = np.full(sizes.shape, np.nan)

    return _make_result(
        x=x,
        mu=mu,
        y=y,
        samplesize=samplesize,
        method=method,
        thresholded=thresholded,
        tree=tree,
        inverse_coefficients=normalized_thresholded * scales,
        splits=splits,
        parents=parents,
        selected_subtree=subtrees[i_cp],
        sizes=sizes,
        prediction_error=prediction_error,
        oracle_prediction_error=oracle_prediction_error,
        cpk=cpk,
        nu=nu,
        gcvnu=gcvnu,
        cpnu=cpnu,
        cv_hhalf=cv_hhalf,
        i_star=i_star,
        i_cp=i_cp,
        selected_size=int(len(subtrees[i_cp])),
        contrast_merged="N.A. (c2f)",
    )


def _make_result(
    *, x, mu, y, samplesize, thresholded, tree, method, **fields
) -> Result:
    """compute results that doesn't depend on the method."""
    fields.setdefault("inverse_coefficients", np.empty(0))
    fields.setdefault("splits", np.empty(0, dtype=int))
    fields.setdefault("parents", np.empty(0, dtype=int))
    fields.setdefault("selected_subtree", np.empty(0, dtype=int))
    return Result(
        x=x,
        mu=mu,
        y=y,
        samplesize=samplesize,
        thresholded=thresholded,
        tree=tree,
        method=method,
        snr_input=compute_snr_db(mu, y - mu),
        snr_thresholded=compute_snr_db(mu, thresholded - mu),
        snr_tree=compute_snr_db(mu, tree - mu),
        mirror_prediction_error=fields["cpnu"],
        **fields,
    )
