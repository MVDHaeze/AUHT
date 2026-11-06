"""Fine-to-coarse bottom-up tree on a graph (2-D grids, masks, meshes, ...).

Built on debug.py (with nd_refactor.patch applied). Key idea: the tree is
constructed on the adjacency graph, then the leaves are re-ordered by a DFS so
that every node owns a contiguous [start, end) range. All the existing 1-D
machinery (coefficients, parents, inverse, DP, Cp/mirror) then runs unchanged
on ``y[perm]``.
"""

from __future__ import annotations

import heapq

import numpy as np

from selection import (
    bottom_up_selection,
)
from auht.f2c.build_tree import (
    _get_contrast_score,
    _make_leaf_nodes,
    _merge_pair,
    _validate_build_inputs,
)


# --------------------------------------------------------------------- graphs
def grid_neighbors(h: int, w: int, connectivity: int = 4) -> list[set[int]]:
    """Adjacency sets of an h x w grid; pixel id = row * w + col."""
    ids = np.arange(h * w).reshape(h, w)
    offsets = [(0, 1), (1, 0)] + ([(1, 1), (1, -1)] if connectivity == 8 else [])
    nbrs: list[set[int]] = [set() for _ in range(h * w)]
    for dr, dc in offsets:
        c0, c1 = max(0, -dc), w - max(0, dc)
        a = ids[: h - dr, c0:c1].ravel().tolist()
        b = ids[dr:, c0 + dc: c1 + dc].ravel().tolist()
        for i, j in zip(a, b):
            nbrs[i].add(j)
            nbrs[j].add(i)
    return nbrs


def path_neighbors(n: int) -> list[set[int]]:
    """The 1-D chain as a graph (regression test against forward_bottom_up_tree)."""
    return [{j for j in (i - 1, i + 1) if 0 <= j < n} for i in range(n)]


# ----------------------------------------------------------------------- tree
def build_graph_tree(signal, neighbors, weights=None, q=1):
    """Greedy fine-to-coarse merging over graph edges (region adjacency graph).

    Same contract as forward_bottom_up_tree: (root, merged_trees, global_mean).
    A region is identified by its smallest pixel id, so on a path graph the
    merge order (ties included) is identical to the 1-D implementation.
    Node "start"/"end" are NOT meaningful until linearize_tree() is called.
    """
    values = list(signal)
    weights = list(np.ones(len(values)) if weights is None else np.asarray(weights))
    _validate_build_inputs(values, weights, q)
    n = len(values)
    if len(neighbors) != n:
        raise ValueError("neighbors must have one entry per observation")

    current = _make_leaf_nodes(values, weights)
    nbrs = [set(s) for s in neighbors]
    version = [0] * n
    heap: list[tuple] = []

    def push(a: int, b: int) -> None:  # a < b
        score = _get_contrast_score(current[a], current[b], q)
        heapq.heappush(heap, (score, a, b, version[a], version[b]))

    for a in range(n):
        for b in nbrs[a]:
            if a < b:
                push(a, b)

    merged_trees = []
    for _ in range(n - 1):
        while True:  # lazy deletion
            if not heap:
                raise ValueError("graph is not connected")
            score, a, b, va, vb = heapq.heappop(heap)
            if (
                current[a] is not None
                and current[b] is not None
                and version[a] == va
                and version[b] == vb
            ):
                break
        node = _merge_pair(current[a], current[b], score)
        node["size"] = current[a].get("size", 1) + current[b].get("size", 1)
        merged_trees.append(node)
        current[a], current[b] = node, None
        version[a] += 1
        for k in nbrs[b]:  # b's neighbours become a's neighbours
            nbrs[k].discard(b)
            if k != a:
                nbrs[k].add(a)
        nbrs[a] |= nbrs[b]
        nbrs[a].discard(a)
        nbrs[a].discard(b)
        nbrs[b] = set()
        for k in nbrs[a]:
            push(min(a, k), max(a, k))

    root = current[0]
    return root, merged_trees, root["mean"]


def linearize_tree(root: dict) -> np.ndarray:
    """Re-label nodes with contiguous [start, end) ranges in DFS leaf order.

    Returns perm with perm[position] = original pixel id. Afterwards use
    y[perm] with every existing 1-D function; map results back with
    out[perm] = result.
    """
    n = root.get("size", 1)
    perm = np.empty(n, dtype=int)
    stack = [(root, 0)]
    while stack:
        node, s = stack.pop()
        if node["left"] is None:
            perm[s] = node["start"]  # leaves still hold their pixel id
        node["start"], node["end"] = s, s + node.get("size", 1)
        if node["left"] is not None:
            left, right = node["left"], node["right"]
            stack.append((left, s))
            stack.append((right, s + left.get("size", 1)))
    return perm


# --------------------------------------------------------------- cross-valid.
def make_graph_cv(neighbors, perm, folds_pixel) -> dict:
    """folds / impute arguments for _bottom_up_cv, in the tree's leaf order."""
    n = len(perm)
    inv = np.empty(n, dtype=int)
    inv[perm] = np.arange(n)
    maxdeg = max(len(s) for s in neighbors)
    padded = -np.ones((n, maxdeg), dtype=int)
    for pix, s in enumerate(neighbors):
        padded[inv[pix], : len(s)] = inv[list(s)]

    def impute(held, y):
        flag = np.zeros(n, dtype=bool)
        flag[held] = True
        nb = padded[held]
        safe = np.maximum(nb, 0)
        ok = (nb >= 0) & ~flag[safe]
        count = ok.sum(1)
        mean = np.where(ok, y[safe], 0.0).sum(1) / np.maximum(count, 1)
        return np.where(count > 0, mean, y[~flag].mean())

    return {"folds": [np.sort(inv[f]) for f in folds_pixel], "impute": impute}


# ---------------------------------------------------------------- end to end
def denoise_image(img, *, mu=None, connectivity=4, q=1, rng=None):
    """Tree -> linearize -> existing selection pipeline -> fit mapped back."""
    h, w = img.shape
    y = np.asarray(img, dtype=float).ravel()
    nbrs = grid_neighbors(h, w, connectivity)
    root, merged, gmean = build_graph_tree(y, nbrs, q=q)
    perm = linearize_tree(root)
    rr, cc = np.divmod(np.arange(h * w), w)
    parity = (rr + cc) % 2  # checkerboard folds: 4-neighbours always in the other fold
    cv = make_graph_cv(nbrs, perm, [np.flatnonzero(parity == p) for p in (0, 1)])
    sel = bottom_up_selection(
        y[perm],
        (root, merged, gmean),
        target=None if mu is None else np.asarray(mu, dtype=float).ravel()[perm],
        rng=rng,
        tree_fn=lambda z: build_graph_tree(z, nbrs, q=q),  # same builder on the null
        cv_kwargs=cv,
    )
    fit = np.empty(h * w)
    fit[perm] = sel.selected_fit
    return fit.reshape(h, w), sel, perm
