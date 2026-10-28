# TODO:

import numpy as np
import math
import heapq
from .threshold import min_gcv_soft


def forward_bottom_up_tree(signal, weights=None, q=1):
    """Build a fine-to-coarse tree by greedily merging the adjacent pair with the
    lowest contrast. O(n log n): a heap holds the candidate pairs and a doubly
    linked list tracks the active segments (identified by their start index)."""
    values = list(signal)
    weights = list(np.ones(len(values)) if weights is None else np.asarray(weights))
    _validate_build_inputs(values, weights, q)

    n = len(values)
    current = _make_leaf_nodes(
        values, weights
    )  # current[i]: active node starting at i, else None
    nxt = list(range(1, n + 1))
    nxt[-1] = -1  # start index of the next active segment (-1: none)
    prv = list(range(-1, n - 1))  # start index of the previous active segment
    version = [0] * n  # bumped whenever the node starting at i changes
    heap = []

    def push(i):
        j = nxt[i]
        if j != -1:
            score = _get_contrast_score(current[i], current[j], q)
            heapq.heappush(heap, (score, i, j, version[i], version[j]))

    for i in range(n - 1):
        push(i)

    merged_trees = []
    for _ in range(n - 1):
        while True:  # lazy deletion: skip entries whose pair no longer exists
            score, i, j, vi, vj = heapq.heappop(heap)
            if (
                current[i] is not None
                and current[j] is not None
                and nxt[i] == j
                and version[i] == vi
                and version[j] == vj
            ):
                break
        node = _merge_pair(current[i], current[j], score)
        merged_trees.append(node)
        current[i], current[j] = node, None
        version[i] += 1
        nxt[i] = nxt[j]
        if nxt[j] != -1:
            prv[nxt[j]] = i
        push(i)  # new pair: (merged node, right neighbour)
        if prv[i] != -1:
            push(prv[i])  # new pair: (left neighbour, merged node)

    root = current[0]
    return root, merged_trees, root["mean"]


def forward_bottom_up_tree_old(signal, weights=None, q=1):
    """[DEPRECATED] Build a fine-to-coarse tree by merging adjacent signal segments.

    This function is kept for backward compatibility and reference purposes.
    Prefer using `forward_bottom_up_tree` for improved performance and maintainability.
    """
    values = list(signal)
    weights = list(np.ones(len(values)) if weights is None else weights)
    _validate_build_inputs(values, weights, q)

    active_node = _make_leaf_nodes(values, weights)
    merged_trees = []

    while (
        len(active_node) > 1
    ):  # stop when only one node remains, which is the root of the tree
        best_index, best_contrast_score = _find_best_merge_index(
            active_node, q
        )  # find the index of the best pair of adjacent nodes to merge based on the contrast score
        left, right = active_node[best_index], active_node[best_index + 1]
        tree_node = _merge_pair(
            left, right, best_contrast_score
        )  # merge the best pair of adjacent nodes into a new node

        merged_trees.append(
            tree_node
        )  # keep track of the merged nodes for later analysis
        # Replace the two merged nodes with their parent node in the active_node list
        active_node[best_index : best_index + 2] = [tree_node]

    global_weighted_mean = active_node[0][
        "mean"
    ]  # the mean of the root node represents the global weighted mean of the entire signal
    return active_node[0], merged_trees, global_weighted_mean


def _get_contrast_score(left: dict, right: dict, q: int = 1) -> float:
    """Compute the contrast score for merging two adjacent nodes using the Haar wavelet."""
    wl = left["weight"]
    wr = right["weight"]
    contrast = (right["mean"] - left["mean"]) / (1 / wr + 1 / wl) ** (q / 2)
    return abs(contrast)


def _validate_build_inputs(
    values: list,
    weights: list,
    q: float,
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


def _find_best_merge_index(active_node: list[dict], q: float) -> tuple[int, float]:
    """Find the index of the best pair of adjacent nodes to merge based on the contrast score."""
    best_index = 0
    best_contrast_score = float(
        "inf"
    )  # initialize the best contrast score to positive infinity
    for i in range(len(active_node) - 1):
        left, right = active_node[i], active_node[i + 1]
        contrast_score = _get_contrast_score(
            left, right, q
        )  # compute the contrast score for the current pair of adjacent nodes
        # determine if the current contrast score is better than the best contrast score found so far
        if contrast_score < best_contrast_score:
            best_contrast_score = contrast_score
            best_index = i

    return best_index, best_contrast_score


def _merge_pair(left: dict, right: dict, contrast_score: float) -> dict:
    total_weight = left["weight"] + right["weight"]
    wl = left["weight"]
    wr = right["weight"]
    return {
        "start": left["start"],
        "end": right["end"],
        "weight": total_weight,
        "mean": (wl * left["mean"] + wr * right["mean"]) / total_weight,
        "left": left,
        "right": right,
        "contrast": right["mean"] - left["mean"],
        "contrast_score": contrast_score,
        "coef": math.sqrt(wl * wr / total_weight) * (left["mean"] - right["mean"]),
    }


def _inverse_bottom_up_tree(root, threshold=0.0):
    out = np.empty(root["end"])
    root_mean = root["mean"]
    stack = [(root, root_mean)]
    while stack:
        node, m = stack.pop()
        if node["left"] is None:
            out[node["start"]] = m
            continue
        l, r = node["left"], node["right"]
        wl, wr, W = l["weight"], r["weight"], node["weight"]
        c = node["coef"]
        c = math.copysign(max(abs(c) - threshold, 0.0), c)
        delta = c * math.sqrt(W / (wl * wr))
        stack.append((l, m + wr / W * delta))
        stack.append((r, m - wl / W * delta))
    return out


def denoise(signal, weights=None, m=50):
    root, merged_trees, _ = forward_bottom_up_tree(signal, weights, q=1)
    coefs = np.array([tree["coef"] for tree in merged_trees])
    _, threshold = min_gcv_soft(coefs, m=m)
    return _inverse_bottom_up_tree(root, threshold), threshold
