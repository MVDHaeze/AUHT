from dataclasses import dataclass

import numpy as np
from .signal import generate_signal
from .build_tree import build_bottom_up_tree
from .metrics import snr_db
from .selection import (
    bottom_up_selection,
    BottomUpSelection,
)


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
) -> Result:
    """Run top-down or bottom-up AUHT model selection.

    ``diagnostics=False`` skips oracle prediction error and cross-validation;
    the top-down path also skips construction of the dense transform matrix.
    """

    rng = np.random.default_rng(seed)
    x, mu, y = generate_signal(samplesize, seed, steps, rng=rng)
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
    i_star = (
        int(np.argmin(oracle_prediction_error))
        if diagnostics
        else int(np.argmin(selection.prediction_error))
    )
    selected_fit = selection.selected_fit
    return Result(
        x=x,
        mu=mu,
        y=y,
        samplesize=samplesize,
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
        i_star=i_star,
        i_cp=selection.i_cp,
        parents=np.empty(0, dtype=int),
        selected_subtree=np.empty(0, dtype=int),
        snr_input=snr_db(mu, y - mu),
        snr_thresholded=snr_db(mu, selected_fit - mu),
        snr_tree=snr_db(mu, selected_fit - mu),
        method="bottom_up",
        selected_size=selection.selected_size,
        bottom_up_selection=selection,
    )
