"""Command-line entry point for the AUHT illustration."""

from __future__ import annotations

import argparse
import time

from .plotting import plot_result
from .simulation import run


def main() -> None:
    """Run the AUHT simulation and plot the results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--samplesize", type=int, default=3000)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--knotsize", type=int, default=17)
    parser.add_argument(
        "--method", choices=["top_down", "bottom_up"], default="top_down"
    )
    parser.add_argument("--q", type=float, default=1.0)
    parser.add_argument(
        "--contrast-merged", choices=["highest", "lowest"], default="lowest"
    )
    parser.add_argument("--mirror-repetitions", type=int, default=1)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    print(
        f"Running {args.method} AUHT denoising with samplesize={args.samplesize}, "
        f"gamma={args.gamma}, knotsize={args.knotsize}, seed={args.seed}",
        flush=True,
    )
    start_time = time.perf_counter()
    result = run(
        args.samplesize,
        args.gamma,
        args.seed,
        diagnostics=not args.no_plot,
        knotsize=args.knotsize,
        method=args.method,
        q=args.q,
        contrast_merged=args.contrast_merged,
        mirror_repetitions=args.mirror_repetitions,
    )
    elapsed_seconds = time.perf_counter() - start_time
    selected_snr_label = "SNR selected fit" if args.method == "bottom_up" else "SNR thr"
    print(
        f"SNR input: {result.snr_input:.3f}; "
        f"{selected_snr_label}: {result.snr_thresholded:.3f}; "
        f"SNR tree: {result.snr_tree:.3f}",
        flush=True,
    )
    if result.selected_size is not None:
        print(f"Selected model size: {result.selected_size}", flush=True)
    print(f"Execution time: {elapsed_seconds:.3f} seconds", flush=True)
    if not args.no_plot:
        plot_result(result)


if __name__ == "__main__":
    main()
