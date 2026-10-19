from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, RangeSlider


def plot_iteration_comparison(
    x: np.ndarray,
    truth: np.ndarray,
    reconstructions_by_method: Mapping[str, Mapping[int, np.ndarray]],
    method_colors: Mapping[str, str],
    methods: str | Sequence[str] | None = None,
):
    """Interactive iteration-by-iteration reconstruction comparison.

    ``methods`` selects which entries of ``reconstructions_by_method`` to
    plot: a single method name, a sequence of names (plotted in that order),
    or ``None`` (default) to plot all of them, as before. The set of
    iterations with a Next/Previous button to step through is computed only
    from the *selected* methods' iterations, not all available methods --
    so narrowing ``methods`` can also widen which iterations are reachable,
    if an unselected method was the one limiting the shared range.
    """
    if not reconstructions_by_method:
        raise ValueError("At least one reconstruction method is required")

    if methods is None:
        selected_methods = list(reconstructions_by_method)
    else:
        selected_methods = [methods] if isinstance(methods, str) else list(methods)
        if not selected_methods:
            raise ValueError("methods must not be empty")
        unknown = [m for m in selected_methods if m not in reconstructions_by_method]
        if unknown:
            available = ", ".join(reconstructions_by_method)
            raise ValueError(
                f"unknown method(s) {unknown!r}; available methods are: {available}"
            )
        missing_colors = [m for m in selected_methods if m not in method_colors]
        if missing_colors:
            raise ValueError(f"no color configured for method(s): {missing_colors!r}")

    reconstructions_by_method = {
        method: reconstructions_by_method[method] for method in selected_methods
    }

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

    # plt.ioff() keeps the figure (and the Buttons attached to it) from
    # auto-rendering the moment they're created -- under ipympl the figure
    # otherwise displays immediately on creation, before display(figure.canvas)
    # below ever runs, producing a duplicate plot.
    with plt.ioff():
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

    # Button click handlers are only weakly referenced by matplotlib's event
    # system (to avoid leaking widgets that forget to disconnect), so nothing
    # keeps previous_button/next_button alive once this function returns
    # except the render()/change_iteration() closure cycle itself -- and a
    # cycle with no external reference into it eventually gets garbage
    # collected, silently killing the buttons. Anchoring them on `figure`,
    # which the caller keeps alive, prevents that.
    figure._buttons = (previous_button, next_button)

    # Initial rendering
    render()

    # Display in Jupyter
    display(figure.canvas)

    return figure


def plot_sse_trace(
    iterations: Sequence[int],
    sse_by_method: Mapping[str, Sequence[float]],
    method_colors: Mapping[str, str],
    *,
    title: str | None = None,
    yscale: str = "linear",
    show: bool = True,
):
    """SSE-vs-iteration comparison with a RangeSlider to zoom into an
    iteration interval.

    ``iterations`` is the shared x-axis (one value per SSE entry);
    ``sse_by_method`` maps a method name to its list of SSE values, one per
    entry of ``iterations``, matched by position. Dragging the slider's two
    handles sets the plot's x-limits to the selected ``[lo, hi]`` interval
    and rescales the y-axis to just the data visible in that window, so a
    long curve (thousands of refinements) can still be inspected closely at
    any scale without re-plotting from scratch.

    ``show=False`` skips the trailing ``plt.show()`` call -- use this in
    Jupyter with an interactive backend (e.g. ``%matplotlib widget``) and
    call ``display(fig.canvas)`` yourself instead, matching how
    ``plot_iteration_comparison`` is used elsewhere in this codebase.
    """
    if not sse_by_method:
        raise ValueError("At least one method's SSE values are required")

    iterations = np.asarray(iterations)
    if iterations.size < 2:
        raise ValueError(
            "iterations must have at least two points to select a range over"
        )

    mismatched = {
        method: len(errors)
        for method, errors in sse_by_method.items()
        if len(errors) != iterations.size
    }
    if mismatched:
        raise ValueError(
            f"sse_by_method entries must match len(iterations)={iterations.size}; "
            f"got {mismatched}"
        )

    missing_colors = [m for m in sse_by_method if m not in method_colors]
    if missing_colors:
        raise ValueError(f"no color configured for method(s): {missing_colors!r}")

    sse_arrays = {
        method: np.asarray(errors, dtype=float)
        for method, errors in sse_by_method.items()
    }

    lo0, hi0 = int(iterations[0]), int(iterations[-1])

    # plt.ioff() keeps the figure (and the RangeSlider attached to it) from
    # auto-rendering the moment they're created -- under ipympl the figure
    # otherwise displays immediately on creation, before this function's own
    # display/show call runs, producing a duplicate plot.
    with plt.ioff():
        figure, axis = plt.subplots(figsize=(10, 6))
        figure.subplots_adjust(bottom=0.25)
        slider_axis = figure.add_axes([0.2, 0.08, 0.6, 0.04])
        range_slider = RangeSlider(
            slider_axis,
            "Iteration range",
            valmin=lo0,
            valmax=hi0,
            valinit=(lo0, hi0),
            valstep=1,
        )

    for method, errors in sse_arrays.items():
        axis.plot(
            iterations,
            errors,
            marker="o",
            markersize=3,
            color=method_colors[method],
            label=method,
        )

    axis.set_xlabel("Refinements")
    axis.set_ylabel("SSE vs. truth")
    axis.set_title(title or f"SSE across the first {hi0} refinements")
    axis.set_yscale(yscale)
    axis.grid(alpha=0.3)
    axis.legend()

    def update(value_range: tuple[float, float]) -> None:
        lo, hi = (int(round(v)) for v in value_range)
        if lo >= hi:
            return  # ignore a degenerate/inverted drag, keep the previous view

        axis.set_xlim(lo, hi)

        visible = (iterations >= lo) & (iterations <= hi)
        if visible.any():
            visible_values = np.concatenate(
                [errors[visible] for errors in sse_arrays.values()]
            )
            y_min, y_max = visible_values.min(), visible_values.max()
            pad = (y_max - y_min) * 0.05 or (abs(y_min) * 0.05 or 1.0)
            axis.set_ylim(y_min - pad, y_max + pad)

        figure.canvas.draw_idle()

    range_slider.on_changed(update)

    # Same weak-reference pitfall as any matplotlib widget: nothing else
    # keeps `range_slider` alive once this function returns except the
    # `update` closure, which has no external reference into it -- anchoring
    # it on `figure` (which the caller keeps alive) prevents the slider from
    # silently going dead after a GC pass, same fix as the Buttons in
    # plot_iteration_comparison.
    figure._widgets = (range_slider,)

    if show:
        plt.show()
    return figure
