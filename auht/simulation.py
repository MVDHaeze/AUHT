"""Simulation and plotting workflow for AUHT tree denoising."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np

from .grid import make_grid, staircase
from .metrics import snr_db
from .plotting import show_as_grey_level_tree
from .selection import (
    cv_sparse_selection,
    max_mass_subtree,
    mirror_correction,
    sample_prediction_error,
)
from .threshold import min_gcv_soft
from .transform import fauht1d, fauht1d_from_refinement, iauht1d


@dataclass
class Result:
    x: np.ndarray
    mu: np.ndarray
    y: np.ndarray
    thresholded: np.ndarray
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


def run(
    samplesize: int = 3000,
    gamma: float = 2.0,
    seed: int = 0,
    diagnostics: bool = True,
    knotsize: int = 17,
) -> Result:
    """Run the simulation.  ``diagnostics=False`` skips the plot-only curves
    (oracle error, cross-validation) and the dense n-by-n transform."""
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
    y = mu + rng.standard_normal(
        samplesize
    )  # modulo from staircase function + normal noise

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
    )


def _best_ticks(upper: float, maximum: int = 9) -> np.ndarray:
    if upper <= 0:
        return np.array([0.0])
    spacing = (upper / maximum) * 0.99
    exponent = np.floor(np.log10(spacing))
    first_digit = int(np.floor(spacing / 10**exponent))
    choices = [0.2, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0]
    spacing = choices[min(max(first_digit, 1), 9) - 1] * 10 ** np.ceil(
        np.log10(spacing)
    )
    return np.arange(0, upper + spacing, spacing)


def plot_result(result: Result) -> None:
    figures = plt.subplots(2, 3, figsize=(17, 8))[1].ravel()
    figures[0].plot(
        result.x, result.y, color="0.65", linewidth=0.8, label="observations"
    )
    figures[0].plot(result.x, result.mu, "r", linewidth=2, label="truth")
    figures[0].set_title("Observations")
    figures[0].legend()
    figures[1].plot(result.x, result.mu, "r", linewidth=2, label="truth")
    figures[1].plot(
        result.x, result.thresholded, "b", linewidth=1.5, label="soft threshold"
    )
    figures[1].set_title("Unstructured selection")
    figures[1].legend()
    figures[2].plot(result.x, result.mu, "r", linewidth=2, label="truth")
    figures[2].plot(result.x, result.tree, "m", linewidth=1.5, label="tree selection")
    figures[2].set_title("Tree structured selection")
    figures[2].legend()

    ax = figures[3]
    o = max(1, len(result.sizes) // 50)
    ax.plot(
        result.sizes[::o],
        result.oracle_prediction_error[::o],
        "o-",
        linewidth=2,
        markersize=6,
        markerfacecolor="white",
        color="black",
    )
    ax.plot(result.sizes, result.prediction_error, color="red", linewidth=2)
    ax.plot(
        result.sizes,
        result.cpk + 2 * (result.nu - result.sizes),
        color="forestgreen",
        linewidth=2,
    )
    ax.plot(result.sizes, result.gcvnu - 1.0, color="magenta", linewidth=2)
    ax.plot(result.sizes, result.cpk, color="black", linewidth=2)
    ax.plot(result.sizes, result.cv_hhalf, color="blue", linewidth=2)
    axis = np.asarray(ax.axis(), dtype=float)
    axis[3] = max(
        2 * np.max(result.prediction_error[result.istar :]),
        2 * np.max(result.cpnu[result.i_cp :]),
    )
    axis[2] = min(0.0, np.min(result.cpk), np.min(result.cv_hhalf))
    ax.axis(axis * np.array([1.0, 1.07, 1.0, 1.0]))
    ax.set_xticks(_best_ticks(result.sizes[-1]))
    ax.set_xlabel(r"model size $\kappa$")
    ax.set_ylabel("criterion value")
    ax.grid(alpha=0.2)
    ax.legend(
        [
            r"$\mathrm{PE}(\widehat{\mathbf{v}}_{\mathrm{O}_\kappa})$",
            r"$\mathrm{PE}(\widehat{\mathbf{v}}_\kappa)$",
            r"$\Lambda(\widehat{\mathbf{v}}_\kappa)$",
            r"$\mathrm{GCV}(\widehat{\mathbf{v}}_\kappa)$",
            r"Naive $C_p$",
            "CV",
        ]
    )

    show_as_grey_level_tree(
        result.parents,
        ax=figures[4],
        one_color=(0.75, 0.75, 0.75),
        max_levels=9,
    )
    show_as_grey_level_tree(
        result.parents,
        result.selected_subtree,
        ax=figures[4],
        one_color=(0.15, 0.15, 0.15),
        max_levels=9,
        label_nodes=True,
    )
    figures[4].set_title("Complete AUHT subtree")

    show_as_grey_level_tree(
        result.parents,
        result.selected_subtree,
        ax=figures[5],
        one_color=(0.15, 0.15, 0.15),
        max_levels=9,
        label_nodes=True,
    )
    figures[5].set_title("Selected AUHT subtree")

    for axis in figures:
        axis.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()
