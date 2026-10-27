from dataclasses import dataclass

import numpy as np
import time
from .signal import generate_signal
from .build_tree import build_bottom_up_tree
from .utils import compute_snr_db
from .selection import (
    bottom_up_selection,
    BottomUpSelection,
    max_mass_subtree,
    mirror_correction,
    cv_sparse_selection,
)

from .threshold import min_gcv_soft
from .information_criteria import compute_information_criteria, compute_sample_mse
from .transform import fauht1d, fauht1d_from_refinement, iauht1d


@dataclass
class Result:
    """Result as a dataclass to store the various values and metrics computed during the simulation and the regression (for ease of access and manipulation in script/notebook)"""

    # SIMULATION
    sim_x: np.ndarray  # the input signal
    sim_mu: np.ndarray  # the true underlying signal
    sim_y: np.ndarray  # the observed signal (input signal with noise)
    sim_sample_size: int  # the size of the sample simulated :)
    sim_y_thresholded: (
        np.ndarray
    )  # the thresholded signal after applying the AUHT method

    sim_method: str  # the method used for the simulation

    # REGRESSION TREES
    rt_tree: np.ndarray  # the constructed tree
    rt_sizes: np.ndarray  # the sizes of the nodes in the tree
    rt_cpk: np.ndarray  # the mallows' Cp statistic for each node
    rt_nu: np.ndarray  # the degrees of freedom for each node
    rt_gcvnu: (
        np.ndarray
    )  # the generalized cross-validation degrees of freedom for each node
    rt_cpnu: np.ndarray  # the cross-validation degrees of freedom for each node
    rt_cv_hhalf: (
        np.ndarray
    )  # the cross-validation half-sample degrees of freedom for each node

    mse_training: np.ndarray  # the prediction error for each node
    mse_oracle: np.ndarray  # the oracle prediction error

    selected_i_star: int  # the index of the selected node based on the prediction error
    selected_i_cp: (
        int  # the index of the selected node based on the mallows' Cp statistic
    )
    selected_size: int  # the size of the selected node

    snr_input: float  # the signal-to-noise ratio of the input signal
    snr_thresholded: float  # the signal-to-noise ratio of the thresholded signal
    snr_tree: float  # the signal-to-noise ratio of the tree signal

    inverse_coefficients: np.ndarray | None = (
        None  # the inverse coefficients of the AUHT transform
    )
    bottom_up_selection: BottomUpSelection | None = None  #
    mse_mirror: np.ndarray | None = None  # the mirror prediction error
    sim_knots_position: np.ndarray | None = (
        None  # the indices of the splits in the signal
    )
    rt_parents: np.ndarray | None = None  # the parent indices of the nodes in the tree
    selected_subtree: np.ndarray | None = None  # the indices of the selected subtree


def run(
    sample_size: int = 3000,
    gamma: float = 2.0,
    seed: int = 0,
    diagnostics: bool = True,
    n_knots: int = 17,
    q: float = 1.0,
    mirror_repetitions: int = 1,
    method: str = "f2c",
    noise_type: str = "gaussian",
) -> Result:
    """Run top-down or bottom-up AUHT model selection."""
    if method not in ("f2c", "c2f"):
        raise ValueError("method should be 'f2c' or 'c2f'")

    print(
        f"Running {method} AUHT denoising with samplesize={sample_size}, "
        f"gamma={gamma}, knots={n_knots}, seed={seed} and {noise_type} noise",
        flush=True,
    )
    start_time = time.perf_counter()

    rng = np.random.default_rng(seed)
    x, mu, y = generate_signal(
        sample_size, seed, n_knots, rng=rng, noise_type=noise_type
    )
    base = dict(x=x, mu=mu, y=y, sample_size=sample_size, method=method)

    if method == "f2c":
        data = _run_f2c(
            **base,
            q=q,
            mirror_repetitions=mirror_repetitions,
            diagnostics=diagnostics,
            rng=rng,
        )
    else:
        data = _run_c2f(**base, gamma=gamma, diagnostics=diagnostics, rng=rng)

    print(f"Execution time: {time.perf_counter() - start_time:.3f} seconds", flush=True)
    return data


def _run_f2c(
    *,
    x,
    mu,
    y,
    sample_size,
    method,
    q,
    mirror_repetitions,
    diagnostics,
    rng,
) -> Result:
    selection = bottom_up_selection(
        y,
        build_bottom_up_tree,
        target=mu if diagnostics else None,
        q=q,
        contrast_merged="lowest",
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

    return Result(
        sim_x=x,
        sim_mu=mu,
        sim_y=y,
        sim_sample_size=sample_size,
        sim_method=method,
        sim_y_thresholded=selected_fit,
        rt_tree=selected_fit,
        rt_sizes=selection.sizes,
        mse_training=selection.prediction_error,
        mse_oracle=oracle_prediction_error,
        rt_cpk=selection.cpk,
        rt_nu=selection.nu,
        rt_gcvnu=selection.gcvnu,
        rt_cpnu=selection.cpnu,
        rt_cv_hhalf=selection.cv,
        selected_i_star=i_star,
        selected_i_cp=selection.i_cp,
        selected_size=selection.selected_size,
        bottom_up_selection=selection,
        snr_input=compute_snr_db(mu, y - mu),
        snr_thresholded=compute_snr_db(mu, selected_fit - mu),
        snr_tree=compute_snr_db(mu, selected_fit - mu),
    )


def _run_c2f(
    *,
    x,
    mu,
    y,
    sample_size,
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

    sizes = np.arange(1, sample_size)
    _, subtrees = max_mass_subtree(normalized**2, parents, sample_size - 1)

    # model selection criteria
    training_error = compute_sample_mse(subtrees, normalized, normalized)
    signal_coefficients = fauht1d_from_refinement(x, mu, splits) / scales
    prediction_error = compute_sample_mse(subtrees, normalized, signal_coefficients)

    # correct the df for the information spent locating the split positions
    mirror = mirror_correction(x, gamma, sizes, rng)
    nu = sizes + mirror * sample_size
    cpk, gcvnu, cpnu = compute_information_criteria(
        training_error, sizes, nu, sample_size
    )

    i_star = int(np.argmin(prediction_error))  # minimizes the true prediction error
    i_cp = int(np.argmin(cpnu))  # Mallows Cp selection

    selected_coefficients = np.zeros_like(coefficients)
    selected_coefficients[subtrees[i_cp]] = coefficients[subtrees[i_cp]]
    tree = iauht1d(x, selected_coefficients, splits)

    if diagnostics:
        transform = fauht1d_from_refinement(x, np.eye(sample_size), splits)
        _, oracle_subtrees = max_mass_subtree(
            signal_coefficients**2, parents, sample_size - 1
        )
        oracle_prediction_error = compute_sample_mse(
            oracle_subtrees, normalized, signal_coefficients
        )
        cv_hhalf = cv_sparse_selection(
            y, transform / scales[:, None], subtrees, max(1, sample_size // 2)
        )
        # recalibrate the CV curve for comparison
        cv_hhalf = cv_hhalf - cv_hhalf[i_star] + prediction_error[i_star]
    else:
        oracle_prediction_error = np.full(sizes.shape, np.nan)
        cv_hhalf = np.full(sizes.shape, np.nan)

    return Result(
        sim_x=x,
        sim_mu=mu,
        sim_y=y,
        sim_sample_size=sample_size,
        sim_method=method,
        sim_y_thresholded=thresholded,
        rt_tree=tree,
        inverse_coefficients=normalized_thresholded * scales,
        sim_knots_position=splits,
        rt_parents=parents,
        selected_subtree=subtrees[i_cp],
        rt_sizes=sizes,
        mse_training=prediction_error,
        mse_oracle=oracle_prediction_error,
        rt_cpk=cpk,
        rt_nu=nu,
        rt_gcvnu=gcvnu,
        rt_cpnu=cpnu,
        rt_cv_hhalf=cv_hhalf,
        selected_i_star=i_star,
        selected_i_cp=i_cp,
        selected_size=int(len(subtrees[i_cp])),
        snr_input=compute_snr_db(mu, y - mu),
        snr_thresholded=compute_snr_db(mu, thresholded - mu),
        snr_tree=compute_snr_db(mu, tree - mu),
    )
