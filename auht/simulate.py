from dataclasses import dataclass
import time
import numpy as np

from auht.f2c.build_tree import forward_bottom_up_tree
from auht.utils.data_generating_process import generate_signal

from auht.utils.metrics import compute_snr_db
from .selection import (
    select_bottom_up,
    BottomUpSelection,
    best_subtrees,
    mirror_correction,
    cv_sparse_selection,
)

from .utils.threshold import min_gcv_soft
from auht.utils.metrics import (
    compute_information_criteria,
    compute_pe_against_target,
)
from .c2f.transform import fauht1d, fauht1d_from_refinement, iauht1d


@dataclass
class Result:
    """Result as a dataclass to store the various values and metrics computed during the simulation and the regression (for ease of access and manipulation in script/notebook/plotting)."""
    # DGP - SIMULATION Variables
    sim: dict[str, np.ndarray]
    # sim_x: np.ndarray  # the input signal
    # sim_mu: np.ndarray  # the true underlying signal
    # sim_y: np.ndarray  # the observed signal (input signal with noise)
    # sim_n: int  # the size of the sample simulated (full signal n = kappas)
    # sim_y_thresholded: np.ndarray  # the thresholded signal after applying the forward AUHT method
    # sim_method: str  # the method used for the simulation, either "f2c" (forward to coarse) or "c2f" (coarse to forward)

    # REGRESSION TREES
    rt_sizes_kappa: np.ndarray  # the sizes of the nodes in the tree (from 1 node to n nodes = kappas) (techniquement n-1 nodes, car on ne compte pas le root node)
    rt_nu: np.ndarray  # the degrees of freedom for each node

    info_criterion: dict[str, np.ndarray]  # For each trees: Mallows Naive and adjusted Cp statistics, GCV, CV 2fold and CV refit
    # rt_cpk: np.ndarray  # the mallows' Cp statistic for each node (naive version)
    # rt_gcvnu: np.ndarray  # the generalized cross-validation degrees of freedom at each nodes
    # rt_cpnu: np.ndarray  # the cross-validation degrees of freedom for each node (adjusted mallows' Cp statistic = lambda)
    # rt_cv_hhalf: np.ndarray  # two-fold cross-validation with half of the data for training and half for testing (what the matlab code did)
    # rt_cv_refit: np.ndarray  # cv but keeping most observations hidden from the fitting process

    # PREDICTION ERROR
    prediction_error: dict[str, np.ndarray]
    # mse_on_truth: np.ndarray  # the true prediction error for each node
    # mse_on_oracle: np.ndarray  # the oracle prediction error
    # sse_on_training: np.ndarray  # the SSE from training

    # NODE SELECTION
    selected_i: dict[str, np.ndarray]  # the index of the selected node for each of the selection criteria (oracle, adjusted Cp, GCV, CV half, CV refit)
    selected_size: dict[str, int]  # the size of the selected tree for each criteria (one more than selected_i because we need to take into account the root node)
    selected_fit: dict[str, np.ndarray]  # the fitted signal for each of the selection criteria (oracle, adjusted Cp, GCV, CV half, CV refit)

    # OPTIONAL
    debug: None
    inverse_coefficients: np.ndarray | None = None  # the inverse coefficients of the AUHT transform
    bottom_up_selection: BottomUpSelection | None = None  #
    mse_mirror: np.ndarray | None = None  # the mirror prediction error
    sim_knots_position: np.ndarray | None = None  # the indices of the splits in the signal
    # the parent indices of the nodes in the tree
    rt_parents: np.ndarray | None = None
    # the indices of the selected subtree
    selected_subtree: np.ndarray | None = None


def run_simulation(
    n: int = 3000,
    n_knots: int = 17,
    method: str = "f2c",
    gamma: int = 2,
    seed: int = 0,

) -> Result:
    """Run top-down or bottom-up AUHT model selection."""
    if method not in ("f2c", "c2f"):
        raise ValueError("method should be 'f2c' or 'c2f'")

    print(f"Running {method} AUHT denoising with samplesize={n} and {n_knots} knots", flush=True)
    start_time = time.perf_counter()

    rng = np.random.default_rng(seed)
    x, mu, y = generate_signal(n, seed, n_knots, rng=rng)
    args = dict(x=x, mu=mu, y=y, n=n, method=method, rng=rng)

    if method == "f2c":
        sim = _run_f2c(**args)
    else:
        print("Need to redo pipeline :) ")
        # sim = _run_c2f(**args, gamma=gamma)

    print(f"Execution time: {time.perf_counter() - start_time:.3f} seconds", flush=True)
    return sim


def _run_f2c(*, x, mu, y, n, method, rng) -> Result:

    root, merged_trees, global_mean = forward_bottom_up_tree(y)
    trees_data = (root, merged_trees, global_mean)
    selection = select_bottom_up(y, tree_data=trees_data, target=mu, rng=rng)
    sim = {"x": x, "mu": mu, "y": y, "n": n, "method": method, "y_threshold": None}

    return Result(
        sim=sim,
        rt_sizes_kappa=selection.sizes,
        rt_nu=selection.nu,
        prediction_error=selection.prediction_error,
        info_criterion=selection.info_criterion,
        selected_i=selection.selected_i,
        selected_size=selection.selected_size,
        selected_fit=selection.selected_fit,
        bottom_up_selection=selection,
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
        compute_pe_against_target(
            subtrees=training_subtrees, coefficients=normalized, target=normalized, normalize=False
        )
    )
    mse_on_truth = compute_pe_against_target(
        subtrees=training_subtrees, coefficients=normalized, target=signal_coefficients, normalize=True
    )

    # correct the df for the information spent locating the split positions
    mhat = mirror_correction(x, gamma, kappas, rng, method=method, mc_n_draws=20)
    nu = kappas + mhat / stdev**2 * n
    cpk, gcvnu, cpnu = compute_information_criteria(sse, kappas, nu, n)

    # minimizes the true prediction error
    i_star = int(np.argmin(mse_on_truth))
    i_cpnu = int(np.argmin(cpnu))  # Mallows Cp selection

    selected_coefficients = np.zeros_like(coefficients)
    selected_coefficients[training_subtrees[i_cpnu]] = coefficients[
        training_subtrees[i_cpnu]
    ]
    tree = iauht1d(x, selected_coefficients, splits)

    transform = fauht1d_from_refinement(x, np.eye(n), splits)
    _, oracle_subtrees = best_subtrees(signal_coefficients**2, parents, n - 1)
    pe_on_oracle = compute_pe_against_target(
        subtrees=oracle_subtrees, coefficients=normalized, target=signal_coefficients, normalize=True
    )
    cv_hhalf = cv_sparse_selection(
        y, transform / scales[:, None], training_subtrees, max(1, n // 2)
    )
    # recalibrate the CV curve for comparison
    cv_hhalf = cv_hhalf - cv_hhalf[i_star] + mse_on_truth[i_star]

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
        selected_subtree=training_subtrees[i_cpnu],
        rt_sizes_kappa=kappas,
        mse_on_truth=mse_on_truth,
        sse_on_training=sse,
        mse_on_oracle=pe_on_oracle,
        rt_cpk=cpk,
        rt_nu=nu,
        rt_gcvnu=gcvnu,
        rt_cpnu=cpnu,
        rt_cv_hhalf=cv_hhalf,
        rt_cv_refit=None,  # not computed in this function
        selected_i_star=i_star,
        selected_i_cpnu=i_cpnu,
        selected_size=int(len(training_subtrees[i_cpnu])),
        debug=training_subtrees,
    )
