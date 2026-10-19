from collections.abc import Mapping, Sequence
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import RangeSlider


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
