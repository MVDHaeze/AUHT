from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button


def plot_iteration_comparison(
    x: np.ndarray,
    truth: np.ndarray,
    reconstructions_by_method: Mapping[str, Mapping[int, np.ndarray]],
    method_colors: Mapping[str, str],
):
    if not reconstructions_by_method:
        raise ValueError("At least one reconstruction method is required")

    iteration_sets = [
        set(reconstructions) for reconstructions in reconstructions_by_method.values()
    ]

    available_iterations = sorted(set.intersection(*iteration_sets))

    if not available_iterations or available_iterations[0] != 0:
        raise ValueError("All methods must provide a shared iteration 0")

    if any(
        current != previous + 1
        for previous, current in zip(
            available_iterations,
            available_iterations[1:],
        )
    ):
        raise ValueError("Shared iterations must be consecutive starting at 0")

    current_index = 0

    # Create figure
    figure, axis = plt.subplots(figsize=(12, 6))

    # Make room for buttons
    figure.subplots_adjust(bottom=0.18)

    # Button positions: [left, bottom, width, height]
    previous_axis = figure.add_axes([0.35, 0.04, 0.10, 0.06])
    next_axis = figure.add_axes([0.55, 0.04, 0.10, 0.06])

    previous_button = Button(previous_axis, "-1")
    next_button = Button(next_axis, "+1")

    # Iteration label
    iteration_text = figure.text(
        0.5,
        0.065,
        "Iteration: 0",
        ha="center",
        va="center",
        fontsize=11,
    )

    def render() -> None:
        iteration = available_iterations[current_index]

        # Clear only the plotting axis, not the button axes
        axis.clear()

        for method, reconstructions in reconstructions_by_method.items():
            reconstruction = reconstructions[iteration]

            error = np.sum((reconstruction - truth) ** 2)

            axis.plot(
                x,
                reconstruction,
                color=method_colors[method],
                label=f"{method} (SSE: {error:.4g})",
            )

        axis.plot(
            x,
            truth,
            color="red",
            alpha=0.7,
            linewidth=1,
            label="Truth",
        )

        axis.set_title(f"FAUHT reconstructions at iteration {iteration}")
        axis.set_xlabel("Grid position")
        axis.set_ylabel("Signal")
        axis.grid(alpha=0.2)
        axis.legend()

        # Update iteration label
        iteration_text.set_text(f"Iteration: {iteration}")

        # Update button appearance
        can_go_previous = current_index > 0
        can_go_next = current_index < len(available_iterations) - 1

        previous_button.ax.set_facecolor("0.85" if can_go_previous else "0.95")
        next_button.ax.set_facecolor("0.85" if can_go_next else "0.95")

        previous_button.label.set_color("black" if can_go_previous else "gray")
        next_button.label.set_color("black" if can_go_next else "gray")

        # Redraw the notebook canvas
        figure.canvas.draw_idle()

    def change_iteration(change: int) -> None:
        nonlocal current_index

        new_index = min(
            max(current_index + change, 0),
            len(available_iterations) - 1,
        )

        if new_index != current_index:
            current_index = new_index
            render()

    # Connect callbacks
    previous_button.on_clicked(lambda event: change_iteration(-1))

    next_button.on_clicked(lambda event: change_iteration(1))

    # Initial rendering
    render()

    # Display in Jupyter
    display(figure.canvas)

    return figure
