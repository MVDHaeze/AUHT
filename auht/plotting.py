"""Matplotlib tree rendering."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np


def _tree_layout(parents: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    parents = np.asarray(parents, dtype=int).reshape(-1)
    children: list[list[int]] = [[] for _ in parents]
    for node, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(node)
    levels: dict[int, int] = {}
    roots = [node for node, parent in enumerate(parents) if parent < 0]
    frontier = roots
    depth = 0
    while frontier:
        next_frontier = []
        for node in frontier:
            levels[node] = depth
            next_frontier.extend(children[node])
        frontier = next_frontier
        depth += 1
    positions: dict[int, float] = {}
    next_position = 0.0

    def assign(node: int) -> float:
        nonlocal next_position
        if not children[node]:
            positions[node] = next_position
            next_position += 1.0
        else:
            positions[node] = float(
                np.mean([assign(child) for child in children[node]])
            )
        return positions[node]

    for root in roots:
        assign(root)
    return (
        np.array([positions.get(node, float(node)) for node in range(len(parents))]),
        np.array([levels.get(node, 0) for node in range(len(parents))]),
    )


def show_as_grey_level_tree(
    parents: Sequence[int] | np.ndarray,
    subtree: Sequence[int] | np.ndarray | None = None,
    *,
    ax: plt.Axes | None = None,
    full_color: str | Sequence[float] = "black",
    one_color: str | Sequence[float] | bool = False,
    min_edge_color: float = 0.3,
    marker_size: float = 8.0,
    edge_width: float = 1.5,
    no_edges: bool = False,
    max_levels: int | None = None,
    label_nodes: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a binary/tree hierarchy using grey-level node colors."""
    if ax is None:
        ax = plt.gca()
    parents = np.asarray(parents, dtype=int).reshape(-1)
    nodes = (
        np.arange(len(parents)) if subtree is None else np.asarray(subtree, dtype=int)
    )
    positions, levels = _tree_layout(parents)
    visible = np.ones(len(parents), dtype=bool)
    if max_levels is not None:
        visible &= levels <= max_levels
    nodes = nodes[(nodes >= 0) & (nodes < len(parents)) & visible[nodes]]

    def color(value: str | Sequence[float]) -> tuple[float, float, float]:
        if isinstance(value, str):
            named = {"k": "black", "w": "white", "r": "red", "g": "green", "b": "blue"}
            value = named.get(value.lower(), value)
        rgb = np.asarray(
            value if not isinstance(value, str) else plt.matplotlib.colors.to_rgb(value)
        )
        return tuple(rgb.tolist())

    node_color = color(full_color)
    if one_color is not False:
        node_colors = [color(one_color if one_color is not True else full_color)] * len(
            nodes
        )
    else:
        values = levels[nodes].astype(float)
        normalized = (values - values.min()) / max(values.max() - values.min(), 1.0)
        node_colors = [tuple((1.0 - value) * np.ones(3)) for value in normalized]

    selected = set(nodes.tolist())
    if not no_edges:
        for node in nodes:
            parent = parents[node]
            if parent in selected:
                edge_value = max(
                    min_edge_color, 0.5 if node_color == (0.0, 0.0, 0.0) else 0.0
                )
                ax.plot(
                    [positions[parent], positions[node]],
                    [np.log1p(levels[parent]), np.log1p(levels[node])],
                    color=tuple(edge_value * np.ones(3)),
                    linewidth=edge_width,
                    zorder=1,
                )
    ax.scatter(
        positions[nodes],
        np.log1p(levels[nodes]),
        s=marker_size**2,
        c=node_colors,
        edgecolors="black",
        linewidths=0.7,
        zorder=2,
    )
    if label_nodes:
        labels = np.arange(1, len(nodes) + 1) if subtree is not None else nodes
        for label, x, y in zip(labels, positions[nodes], np.log1p(levels[nodes])):
            ax.annotate(
                str(label),
                (x, y),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=8,
                ha="left",
                va="bottom",
                zorder=3,
            )
    ax.set_yticks(np.log1p(np.arange((max(levels[nodes]) if len(nodes) else 0) + 1)))
    ax.set_yticklabels(np.arange((max(levels[nodes]) if len(nodes) else 0) + 1))
    ax.set_xlabel("node position")
    ax.set_ylabel("level")
    return positions, np.log1p(levels)


showasgreyleveltree = show_as_grey_level_tree
