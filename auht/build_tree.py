# TODO:

import numpy as np


def build_bottom_up_tree(signal: list, weights=None, q=1, contrast_merged="lowest"):
    """Build a fine-to-coarse tree by merging adjacent signal segments."""
    values = list(signal)
    weights = list(np.ones(len(values)) if weights is None else weights)
    _validate_build_inputs(values, weights, q, contrast_merged)

    active_node = _make_leaf_nodes(values, weights)
    merged_trees = []

    while (
        len(active_node) > 1
    ):  # stop when only one node remains, which is the root of the tree
        best_index, best_contrast_score = _find_best_merge_index(
            active_node, q, contrast_merged
        )  # find the index of the best pair of adjacent nodes to merge based on the contrast score
        left, right = active_node[best_index], active_node[best_index + 1]
        tree_node = _merge_pair(
            left, right, best_contrast_score
        )  # merge the best pair of adjacent nodes into a new node

        merged_trees.append(
            tree_node
        )  # keep track of the merged nodes for later analysis
        active_node[best_index : best_index + 2] = [
            tree_node
        ]  # replace the two merged nodes with the new node in the active_node list

    global_weighted_mean = active_node[0][
        "mean"
    ]  # the mean of the root node represents the global weighted mean of the entire signal
    return active_node[0], merged_trees, global_weighted_mean


def _get_contrast_score(
    left: dict, right: dict, q: int, wavelet: str = "Haar"
) -> float:
    """Compute the contrast score for merging two adjacent nodes based on the specified wavelet type. By default, the Haar wavelet is used."""
    if wavelet == "Haar":
        wl = left["weight"]
        wr = right["weight"]
        contrast = (right["mean"] - left["mean"]) / (1 / wr + 1 / wl) ** (q / 2)
        return abs(contrast)
    else:
        raise ValueError("unsupported wavelet")


def _validate_build_inputs(
    values: list, weights: list, q: float, contrast_merged: str
) -> None:
    """Make sure the inputs for building the bottom-up tree are valid. Should return None if valid, otherwise raise ValueError with a descriptive message."""
    if len(weights) != len(values):
        raise ValueError("signal and weights must have the same length")
    if any(w <= 0 for w in weights):
        raise ValueError("weights must be positive")
    if len(values) == 0:
        raise ValueError("no signal")
    if q <= 0:
        raise ValueError("q must be positive")
    if contrast_merged not in ["highest", "lowest"]:
        raise ValueError("contrast_merged must be either 'highest' or 'lowest'")


def _make_leaf_nodes(values: list, weights: list) -> list[dict]:
    """Create leaf nodes for the bottom-up tree from the input signal and weights."""
    return [
        {
            "start": i,
            "end": i + 1,
            "weight": weights[i],
            "mean": values[i],
            "left": None,
            "right": None,
            "contrast": None,
        }
        for i in range(len(values))
    ]


def _find_best_merge_index(
    active_node: list[dict], q: float, contrast_merged: str
) -> tuple[int, float]:
    """Find the index of the best pair of adjacent nodes to merge based on the contrast score."""
    best_index = 0
    best_contrast_score = (
        -float("inf") if contrast_merged == "highest" else float("inf")
    )  # initialize the best contrast score to negative infinity for "highest" or positive infinity for "lowest"

    for i in range(len(active_node) - 1):
        left, right = active_node[i], active_node[i + 1]
        contrast_score = _get_contrast_score(
            left, right, q
        )  # compute the contrast score for the current pair of adjacent nodes
        is_better = (
            contrast_score > best_contrast_score
            if contrast_merged == "highest"
            else contrast_score < best_contrast_score
        )  # determine if the current contrast score is better than the best contrast score found so far based on the specified contrast_merged criterion
        if is_better:
            best_contrast_score = contrast_score
            best_index = i

    return best_index, best_contrast_score


def _merge_pair(left: dict, right: dict, contrast_score: float) -> dict:
    total_weight = left["weight"] + right["weight"]
    return {
        "start": left["start"],
        "end": right["end"],
        "weight": total_weight,
        "mean": (left["weight"] * left["mean"] + right["weight"] * right["mean"])
        / total_weight,
        "left": left,
        "right": right,
        "contrast": right["mean"] - left["mean"],
        "contrast_score": contrast_score,
    }


__all__ = ["build_bottom_up_tree"]
