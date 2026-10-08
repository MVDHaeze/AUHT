import numpy as np


def build_bottom_up_tree(signal, weights=None, q=1, contrast_merged="highest"):
    """Build a fine-to-coarse hierarchical tree from the input signal based on the specified criterion."""
    values = list(signal)
    weights = list(np.ones(len(values)) if weights is None else weights)
    _validate_build_inputs(values, weights, q, contrast_merged)

    active_node = _make_leaf_nodes(values, weights)
    merged_trees = []

    while len(active_node) > 1:
        best_index, best_contrast_score = _find_best_merge_index(
            active_node, q, contrast_merged
        )
        left, right = active_node[best_index], active_node[best_index + 1]
        tree_node = _merge_pair(left, right, best_contrast_score)

        merged_trees.append(tree_node)
        active_node[best_index : best_index + 2] = [tree_node]

    global_weighted_mean = active_node[0][
        "mean"
    ]  # the global weighted mean of the signal is the last node's mean, which is the mean of the entire signal

    return active_node[0], merged_trees, global_weighted_mean


def _get_contrast_score(left, right, q) -> float:
    """Compute the contrast score between two nodes based on their means and weights according to the formula in cf 1."""
    wl = left["weight"]
    wr = right["weight"]

    contrast = (right["mean"] - left["mean"]) / (1 / wr + 1 / wl) ** (q / 2)
    contrast_score = abs(contrast)

    return contrast_score


def _validate_build_inputs(
    values: list, weights: list, q: float, contrast_merged: str
) -> None:
    """make sure the inputs to build_bottom_up_tree are valid."""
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
    """Build the N singleton leaf nodes that seed the merge tree."""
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
    """Scan the adjacent pairs of ``active_node`` and return the index of
    the pair to merge next, with its contrast score.
    """
    best_index = 0
    best_contrast_score = (
        -float("inf") if contrast_merged == "highest" else float("inf")
    )

    for i in range(len(active_node) - 1):
        left, right = active_node[i], active_node[i + 1]
        contrast_score = _get_contrast_score(left, right, q)

        is_better = (
            contrast_score > best_contrast_score
            if contrast_merged == "highest"
            else contrast_score < best_contrast_score
        )
        if is_better:
            best_contrast_score = contrast_score
            best_index = i

    return best_index, best_contrast_score


def _merge_pair(left: dict, right: dict, contrast_score: float) -> dict:
    """Combine two adjacent nodes into their parent tree node."""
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
