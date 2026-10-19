"""Matplotlib tree rendering."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button
from ..transform import fauht1d_from_refinement, iauht1d

if TYPE_CHECKING:
    from ..simulation import Result

_INTERACTIVE_BUTTONS: list[tuple[Button, Button]] = []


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
    if result.method == "bottom_up":
        figure, axes = plt.subplots(1, 2, figsize=(13, 4))
        axes[0].plot(
            result.x, result.y, color="0.7", linewidth=0.8, label="observations"
        )
        axes[0].plot(result.x, result.mu, "r", linewidth=2, label="truth")
        axes[0].plot(
            result.x,
            result.tree,
            color="navy",
            linewidth=1.5,
            label=f"selected bottom-up fit ({result.selected_size} pieces)",
        )
        axes[0].set_title("Bottom-up AUHT selection")
        axes[0].legend()
        axes[0].grid(alpha=0.2)

        axes[1].plot(
            result.sizes, result.prediction_error, color="red", label="prediction error"
        )
        if np.isfinite(result.oracle_prediction_error).any():
            axes[1].plot(
                result.sizes,
                result.oracle_prediction_error,
                color="black",
                label="oracle prediction error",
            )
        axes[1].plot(
            result.sizes, result.cpnu, color="forestgreen", label="adjusted Cp"
        )
        axes[1].plot(result.sizes, result.gcvnu, color="magenta", label="adjusted GCV")
        if np.isfinite(result.cv_hhalf).any():
            axes[1].plot(result.sizes, result.cv_hhalf, color="blue", label="CV")
        axes[1].set_xlabel("model size (pieces)")
        axes[1].set_ylabel("criterion value")
        axes[1].set_title("Bottom-up model-size selection")
        axes[1].legend()
        axes[1].grid(alpha=0.2)
        figure.tight_layout()
        plt.show()
        return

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

    # Interactive partial IAUHT reconstruction.
    iteration_count = len(result.inverse_coefficients) - 1
    current_iteration = 0

    initial_coefficients = result.inverse_coefficients.copy()
    initial_coefficients[1:] = 0.0
    initial_reconstruction = iauht1d(result.x, initial_coefficients, result.splits)

    interactive_fig, interactive_ax = plt.subplots(figsize=(10, 4), num=2)
    interactive_fig.subplots_adjust(bottom=0.22)
    interactive_ax.plot(
        result.x, result.y, color="0.75", linewidth=0.7, label="observations"
    )
    interactive_ax.plot(result.x, result.mu, "r", linewidth=2, label="truth")
    (reconstruction_line,) = interactive_ax.plot(
        result.x,
        initial_reconstruction,
        "b",
        linewidth=1.5,
        label="IAUHT reconstruction",
    )
    title = interactive_ax.set_title(
        f"IAUHT iteration: {current_iteration} / {iteration_count}"
    )
    interactive_ax.legend()
    interactive_ax.grid(alpha=0.2)

    minus_ax = interactive_fig.add_axes([0.35, 0.07, 0.12, 0.08])
    plus_ax = interactive_fig.add_axes([0.53, 0.07, 0.12, 0.08])
    minus_button = Button(minus_ax, "−")
    plus_button = Button(plus_ax, "+")

    def update_reconstruction(iteration: int) -> None:
        nonlocal current_iteration
        current_iteration = max(0, min(iteration, iteration_count))
        coefficients = result.inverse_coefficients.copy()
        coefficients[current_iteration + 1 :] = 0.0
        reconstruction_line.set_ydata(iauht1d(result.x, coefficients, result.splits))
        title.set_text(f"IAUHT iteration: {current_iteration} / {iteration_count}")
        interactive_ax.relim()
        interactive_ax.autoscale_view()
        interactive_fig.canvas.draw_idle()

    minus_button.on_clicked(lambda _event: update_reconstruction(current_iteration - 1))
    plus_button.on_clicked(lambda _event: update_reconstruction(current_iteration + 1))
    _INTERACTIVE_BUTTONS.append((minus_button, plus_button))

    # Interactive view of the selected subtree and its tree reconstruction.
    tree_coefficients = fauht1d_from_refinement(result.x, result.y, result.splits)
    selected_nodes = np.sort(np.asarray(result.selected_subtree, dtype=int))
    selected_splits = selected_nodes[selected_nodes > 0]
    selected_count = 0

    interactive_tree_fig, (tree_ax, signal_ax) = plt.subplots(
        1, 2, figsize=(14, 5), num=3
    )
    interactive_tree_fig.suptitle("Figure 3: Selected AUHT subtree and reconstruction")
    interactive_tree_fig.subplots_adjust(bottom=0.22)

    signal_ax.plot(result.x, result.mu, "r", linewidth=2, label="truth")
    signal_ax.axhline(
        tree_coefficients[0],
        color="darkorange",
        linestyle="--",
        linewidth=1.2,
        label=f"global weighted mean = {tree_coefficients[0]:.4g}",
    )
    signal_ax.plot(
        result.x,
        result.tree,
        color="0.45",
        linewidth=1.5,
        label="full tree selection",
    )
    (partial_tree_line,) = signal_ax.plot(
        result.x,
        np.full_like(result.x, tree_coefficients[0]),
        "b",
        linewidth=1.5,
        label="selected values",
    )
    signal_ax.legend()
    signal_ax.grid(alpha=0.2)

    def update_tree_selection(count: int) -> None:
        nonlocal selected_count
        selected_count = max(0, min(count, len(selected_splits)))

        active_nodes = np.concatenate(
            (selected_nodes[selected_nodes == 0], selected_splits[:selected_count])
        )
        partial_coefficients = np.zeros_like(tree_coefficients)
        partial_coefficients[active_nodes] = tree_coefficients[active_nodes]
        partial_tree_line.set_ydata(
            iauht1d(result.x, partial_coefficients, result.splits)
        )
        signal_ax.set_title(
            f"Tree selection: {selected_count} / {len(selected_splits)} split values"
        )

        tree_ax.clear()
        show_as_grey_level_tree(
            result.parents,
            result.selected_subtree,
            ax=tree_ax,
            one_color=(0.65, 0.65, 0.65),
            max_levels=9,
        )
        show_as_grey_level_tree(
            result.parents,
            active_nodes,
            ax=tree_ax,
            one_color=(0.15, 0.15, 0.15),
            max_levels=9,
        )
        tree_ax.set_title("Selected AUHT subtree")
        interactive_tree_fig.canvas.draw_idle()

    minus_ax = interactive_tree_fig.add_axes([0.36, 0.07, 0.1, 0.08])
    plus_ax = interactive_tree_fig.add_axes([0.54, 0.07, 0.1, 0.08])
    minus_button = Button(minus_ax, "−")
    plus_button = Button(plus_ax, "+")

    minus_button.on_clicked(lambda _event: update_tree_selection(selected_count - 1))
    plus_button.on_clicked(lambda _event: update_tree_selection(selected_count + 1))
    _INTERACTIVE_BUTTONS.append((minus_button, plus_button))
    update_tree_selection(selected_count)

    plt.show()
