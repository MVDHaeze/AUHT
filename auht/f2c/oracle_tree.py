import numpy as np


def _maxplus(a: np.ndarray, b: np.ndarray, K: int) -> np.ndarray:
    """c[k] = max_{i+j=k} a[i] + b[j], truncated to length K+1."""
    if len(a) > len(b):
        a, b = b, a
    L = min(len(a) + len(b) - 1, K + 1)
    c = np.full(L, -np.inf)
    for i, ai in enumerate(a):  # loop over the shorter array
        if i >= L:
            break
        m = min(len(b), L - i)
        np.maximum(c[i : i + m], b[:m] + ai, out=c[i : i + m])
    return c


def best_subtree_gains(
    gain: np.ndarray, parents: np.ndarray, kmax: int | None = None
) -> np.ndarray:
    """Max total gain over rooted subtrees of each size (index i <-> kappa = i + 1).

    parents[j] = index of the parent coefficient, -1 for a root.
    """
    gain = np.asarray(gain, float)
    parents = np.asarray(parents, int)
    m = gain.size
    K = m if kmax is None else min(kmax, m)

    children = [[] for _ in range(m)]
    roots = []
    for j, p in enumerate(parents):
        (roots if p < 0 else children[p]).append(j)

    order, stack = [], list(roots)  # preorder: parents before children
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(children[v])

    arr = {}
    for v in reversed(order):  # children before parents
        conv = np.array([0.0])
        for c in children[v]:
            conv = _maxplus(conv, arr.pop(c), K)
        arr[v] = np.r_[0.0, gain[v] + conv][: K + 1]  # v included, plus k-1 below it

    top = np.array([0.0])
    for r in roots:
        top = _maxplus(top, arr.pop(r), K)
    return top[1:]


def oracle_pe(fit_coefs, target_coefs, parents, kmax=None) -> np.ndarray:
    """pe_oracle(kappa): PE of the best size-kappa subtree, fit = noisy coefficients."""
    f = np.asarray(fit_coefs, float)
    t = np.asarray(target_coefs, float)
    best = best_subtree_gains(2 * f * t - f**2, parents, kmax)
    return (np.sum(t**2) - best) / f.size


def bottom_up_parents(merged_trees: list[dict]) -> np.ndarray:
    parents = np.full(len(merged_trees) + 1, -1)  # coefficient 0 = global mean (root)
    owner = {}
    for s, nd in enumerate(reversed(merged_trees), start=1):  # root-first
        parents[s] = 0 if s == 1 else owner[(nd["start"], nd["end"])]
        owner[(nd["left"]["start"], nd["left"]["end"])] = s
        owner[(nd["right"]["start"], nd["right"]["end"])] = s
    return parents
