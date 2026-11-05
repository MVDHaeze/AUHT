from dataclasses import dataclass
import time
import numpy as np

from auht.build_tree import forward_bottom_up_tree
from .signal import generate_signal

from .utils import compute_snr_db
from .selection import (
    bottom_up_selection,
    BottomUpSelection,
    best_subtrees,
    mirror_correction,
    cv_sparse_selection,
)

from .threshold import min_gcv_soft
from .information_criteria import (
    compute_information_criteria,
    compute_mse_against_target,
)
from .transform import fauht1d, fauht1d_from_refinement, iauht1d


@dataclass
class Result:
    """Result as a dataclass to store the various values and metrics computed during the simulation and the regression (for ease of access and manipulation in script/notebook)"""

    # SIMULATION
    sim_x: np.ndarray  # the input signal
    sim_mu: np.ndarray  # the true underlying signal
    sim_y: np.ndarray  # the observed signal (input signal with noise)
    sim_n: int  # the size of the sample simulated :)
    sim_y_thresholded: (
        np.ndarray
    )  # the thresholded signal after applying the AUHT method

    sim_method: str  # the method used for the simulation

    # REGRESSION TREES
    rt_final_tree: np.ndarray  # the constructed tree
    rt_sizes_kappa: np.ndarray  # the sizes of the nodes in the tree
    rt_cpk: np.ndarray  # the mallows' Cp statistic for each node
    rt_nu: np.ndarray  # the degrees of freedom for each node
    rt_gcvnu: (
        np.ndarray
    )  # the generalized cross-validation degrees of freedom for each node
    rt_cpnu: np.ndarray  # the cross-validation degrees of freedom for each node
    rt_cv_hhalf: (
        np.ndarray
    )  # the cross-validation half-sample degrees of freedom for each node
    rt_cv_refit: (
        np.ndarray
    )  # the cross-validation refit degrees of freedom for each node
    pe_on_s: np.ndarray  # the prediction error for each node
    pe_sse: np.ndarray
    pe_on_oracle: np.ndarray  # the oracle prediction error

    selected_i_star: int  # the index of the selected node based on the prediction error
    selected_i_cp: (
        int  # the index of the selected node based on the mallows' Cp statistic
    )
    selected_size: int  # the size of the selected node

    snr_input: float  # the signal-to-noise ratio of the input signal
    snr_thresholded: float  # the signal-to-noise ratio of the thresholded signal
    snr_tree: float  # the signal-to-noise ratio of the tree signal
    debug: None
    inverse_coefficients: np.ndarray | None = (
        None  # the inverse coefficients of the AUHT transform
    )
    bottom_up_selection: BottomUpSelection | None = None  #
    mse_mirror: np.ndarray | None = None  # the mirror prediction error
    sim_knots_position: np.ndarray | None = (
        None  # the indices of the splits in the signal
    )
    # the parent indices of the nodes in the tree
    rt_parents: np.ndarray | None = None
    # the indices of the selected subtree
    selected_subtree: np.ndarray | None = None


def run(
    n: int = 3000,
    gamma: float = 2.0,
    seed: int = 0,
    n_knots: int = 17,
    method: str = "f2c",
) -> Result:
    """Run top-down or bottom-up AUHT model selection."""
    if method not in ("f2c", "c2f"):
        raise ValueError("method should be 'f2c' or 'c2f'")

    print(
        f"Running {method} AUHT denoising with samplesize={n}, "
        f"gamma={gamma}, knots={n_knots}, seed={seed}",
        flush=True,
    )
    start_time = time.perf_counter()

    rng = np.random.default_rng(seed)
    x, mu, y = generate_signal(n, seed, n_knots, rng=rng)
    base = dict(x=x, mu=mu, y=y, n=n, method=method)

    if method == "f2c":
        data = _run_f2c(
            **base,
            rng=rng,
        )
    else:
        data = _run_c2f(**base, gamma=gamma, rng=rng)

    print(f"Execution time: {time.perf_counter() - start_time:.3f} seconds", flush=True)
    return data


def _run_f2c(
    *,
    x,
    mu,
    y,
    n,
    method,
    rng,
) -> Result:

    kappas = np.arange(1, n)
    root, merged_trees, global_mean = forward_bottom_up_tree(y)
    trees_data = (root, merged_trees, global_mean)

    selection = bottom_up_selection(
        y,
        tree_data=trees_data,
        target=mu,
        rng=rng,
    )

    mse_on_oracle = selection.sse_on_oracle
    i_star = int(np.argmin(mse_on_oracle))  # should be pe_on_s
    i_cp = selection.i_cp

    selected_fit = selection.selected_fit

    return Result(
        sim_x=x,
        sim_mu=mu,
        sim_y=y,
        sim_n=n,
        sim_method=method,
        sim_y_thresholded=selected_fit,
        rt_final_tree=selected_fit,
        rt_sizes_kappa=selection.sizes,
        pe_on_s=selection.prediction_error,
        pe_on_oracle=mse_on_oracle,
        pe_sse=selection.prediction_error,
        rt_cpk=selection.cpk,
        rt_nu=selection.nu,
        rt_gcvnu=selection.gcvnu,
        rt_cpnu=selection.cpnu,
        rt_cv_hhalf=selection.cv_half,
        rt_cv_refit=selection.cv_refit,
        selected_i_star=i_star,
        selected_i_cp=selection.i_cp,
        selected_size=int(selection.selected_size),
        bottom_up_selection=selection,
        snr_input=compute_snr_db(mu, y - mu),
        snr_thresholded=compute_snr_db(mu, selected_fit - mu),
        snr_tree=compute_snr_db(mu, selected_fit - mu),
        debug=merged_trees,
    )


def _run_c2f(
    *,
    x,
    mu,
    y,
    n,
    method,
    gamma,
    rng,
    stdev=1,
) -> Result:
    ### Variance estimation ###
    coefficients, splits, parents, scales = fauht1d(x, y, gamma, return_scales=True)
    scales[scales < np.finfo(float).eps] = 1.0
    normalized = coefficients / scales
    normalized_thresholded, _ = min_gcv_soft(normalized)
    y_thresholded = iauht1d(x, normalized_thresholded * scales, splits)

    ### Tree structured selection ####
    kappas = np.arange(1, n)

    _, training_subtrees = best_subtrees(normalized**2, parents, n - 1)

    # model selection criteria

    signal_coefficients = fauht1d_from_refinement(x, mu, splits) / scales

    sse = (
        compute_mse_against_target(
            subtrees=training_subtrees, coefficients=normalized, target=normalized
        )
        * n
    )
    pe_on_s = compute_mse_against_target(
        subtrees=training_subtrees, coefficients=normalized, target=signal_coefficients
    )

    # correct the df for the information spent locating the split positions
    mhat = mirror_correction(x, gamma, kappas, rng, method=method, mc_n_draws=20)
    nu = kappas + mhat / stdev**2 * n
    cpk, gcvnu, cpnu = compute_information_criteria(sse, kappas, nu, n)

    # minimizes the true prediction error
    i_star = int(np.argmin(pe_on_s))
    i_cp = int(np.argmin(cpnu))  # Mallows Cp selection

    selected_coefficients = np.zeros_like(coefficients)
    selected_coefficients[training_subtrees[i_cp]] = coefficients[
        training_subtrees[i_cp]
    ]
    tree = iauht1d(x, selected_coefficients, splits)

    transform = fauht1d_from_refinement(x, np.eye(n), splits)
    _, oracle_subtrees = best_subtrees(signal_coefficients**2, parents, n - 1)
    pe_on_oracle = compute_mse_against_target(
        subtrees=oracle_subtrees, coefficients=normalized, target=signal_coefficients
    )
    cv_hhalf = cv_sparse_selection(
        y, transform / scales[:, None], training_subtrees, max(1, n // 2)
    )
    # recalibrate the CV curve for comparison
    cv_hhalf = cv_hhalf - cv_hhalf[i_star] + pe_on_s[i_star]

    return Result(
        sim_x=x,
        sim_mu=mu,
        sim_y=y,
        sim_n=n,
        sim_method=method,
        sim_y_thresholded=y_thresholded,
        rt_final_tree=tree,
        inverse_coefficients=normalized_thresholded * scales,
        sim_knots_position=splits,
        rt_parents=parents,
        selected_subtree=training_subtrees[i_cp],
        rt_sizes_kappa=kappas,
        pe_on_s=pe_on_s,
        pe_sse=sse,
        pe_on_oracle=pe_on_oracle,
        rt_cpk=cpk,
        rt_nu=nu,
        rt_gcvnu=gcvnu,
        rt_cpnu=cpnu,
        rt_cv_hhalf=cv_hhalf,
        rt_cv_refit=None,  # TODO: implement refit CV for c2f
        selected_i_star=i_star,
        selected_i_cp=i_cp,
        selected_size=int(len(training_subtrees[i_cp])),
        snr_input=compute_snr_db(mu, y - mu),
        snr_thresholded=compute_snr_db(mu, y_thresholded - mu),
        snr_tree=compute_snr_db(mu, tree - mu),
        debug=training_subtrees,
    )
