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
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    print(
        f"Running AUHT denoising with samplesize={args.samplesize}, "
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
    )
    elapsed_seconds = time.perf_counter() - start_time
    print(
        f"SNR input: {result.snr_input:.3f}; "
        f"SNR thr: {result.snr_thresholded:.3f}; "
        f"SNR tree: {result.snr_tree:.3f}",
        flush=True,
    )
    print(f"Execution time: {elapsed_seconds:.3f} seconds", flush=True)
    if not args.no_plot:
        plot_result(result)


if __name__ == "__main__":
    main()
