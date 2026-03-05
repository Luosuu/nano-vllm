"""Shared CLI argument helpers for Proton profiler integration.

Provides argparse flag setup and profiler lifecycle management
reusable across bench.py, example.py, and other entry points.
"""

import argparse

from nanovllm.profiler import ProtonProfiler, set_profiler


def add_profiler_args(parser: argparse.ArgumentParser) -> None:
    """Add --profiler and --proton-* flags to an argument parser.

    Args:
        parser: The argparse parser to add profiler flags to.
    """
    parser.add_argument(
        "--profiler",
        type=str,
        choices=["proton"],
        default=None,
        help="Enable profiling. Currently only 'proton' is supported.",
    )
    parser.add_argument(
        "--proton-dir",
        type=str,
        default=None,
        help="Output directory for Proton profiler files (required when --profiler proton).",
    )
    parser.add_argument(
        "--proton-context",
        type=str,
        choices=["shadow", "python"],
        default="shadow",
        help="Proton context mode (default: shadow).",
    )
    parser.add_argument(
        "--proton-data",
        type=str,
        choices=["tree", "trace"],
        default="tree",
        help="Proton output format (default: tree).",
    )
    parser.add_argument(
        "--proton-backend",
        type=str,
        choices=["cupti", "roctracer", "instrumentation"],
        default=None,
        help="GPU backend for Proton (default: auto).",
    )
    parser.add_argument(
        "--proton-mode",
        type=str,
        default=None,
        help="Proton profiling mode (e.g., periodic_flushing).",
    )
    parser.add_argument(
        "--proton-hook",
        type=str,
        choices=["triton"],
        default=None,
        help="Kernel hook for Proton (default: None).",
    )


def create_profiler_from_args(args: argparse.Namespace) -> ProtonProfiler | None:
    """Create a ProtonProfiler from parsed CLI arguments.

    Returns None if --profiler is not set.
    Raises ValueError if --profiler proton is set without --proton-dir.

    Args:
        args: Parsed argparse namespace with profiler flags.

    Returns:
        A configured ProtonProfiler instance, or None.
    """
    if args.profiler is None:
        return None

    if args.proton_dir is None:
        raise ValueError("--proton-dir is required when --profiler proton is set")

    profiler = ProtonProfiler(
        output_dir=args.proton_dir,
        rank=0,
        context=args.proton_context,
        data=args.proton_data,
        backend=args.proton_backend or "auto",
        hook=args.proton_hook,
        mode=args.proton_mode,
    )
    # Register as global singleton so scope annotations are active
    set_profiler(profiler)
    return profiler


def print_profiler_status(profiler: ProtonProfiler) -> None:
    """Print profiler output file paths to stdout.

    Args:
        profiler: The profiler whose status to print.
    """
    status = profiler.get_status()
    print(f"\nProton profiler output directory: {status['output_dir']}")
    if status["output_files"]:
        print("Output files:")
        for f in status["output_files"]:
            print(f"  {f}")
    else:
        print("No output files found (this is normal for short runs).")
