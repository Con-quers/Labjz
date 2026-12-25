"""Compare serial CSR to static OpenMP row parallelism on identical inputs."""

import argparse
from datetime import datetime
import os
from pathlib import Path

from run_baseline import (ROOT, SIZES, WIDTHS, build_and_test, measure,
                          metadata, save_results, set_cpus, summarize)


THREADS = (1, 2, 4, 8, 16, 32)


def compare(exe, size, width, order, counts):
    """Move the serial reference from first to last to middle across three rounds."""
    modes = (None, *counts)
    split = (len(modes) + 1) // 2
    runs = (modes, modes[::-1], modes[split:] + modes[:split])
    groups = {mode: [] for mode in modes}
    samples = []
    for run, sequence in enumerate(runs, 1):
        for position, threads in enumerate(sequence, 1):
            if order:
                set_cpus(order[:threads or 1])
            batch = measure(exe, size, width, threads)
            for sample in batch:
                sample.update(round=run, position=position)
            samples.extend(batch)
            groups[threads].extend(batch)

    checks = {(s["checksum"], s["max_abs_error"]) for s in samples}
    if len(checks) != 1:
        raise ValueError(f"Outputs differ across kernels or rounds for N={size}, K={width}")
    summaries = [summarize(groups[mode]) for mode in modes]
    reference = float(summaries[0]["median_ms"])
    for row in summaries:
        speedup = reference / float(row["median_ms"])
        row.update(rounds=len(runs), speedup=f"{speedup:.8f}",
                   efficiency=f"{speedup / row['threads']:.8f}")
    return samples, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New or empty directory for this run")
    parser.add_argument("--threads", type=int, nargs="+", choices=THREADS, default=THREADS,
                        help="OpenMP team sizes; a serial reference is always measured")
    parser.add_argument("--cpu-order", type=int, nargs="+",
                        help="Use the first p logical CPUs for each p-thread process (serial uses one)")
    args = parser.parse_args()
    order = args.cpu_order
    if len(set(args.threads)) != len(args.threads):
        parser.error("Do not repeat team sizes")
    if order and (len(set(order)) != len(order) or len(order) < max(args.threads)
                  or min(order) < 0 or max(order) >= (os.cpu_count() or 1)):
        parser.error("Provide distinct, valid CPU IDs for at least the largest team")
    out = args.output or ROOT / "build" / "runs" / datetime.now().strftime("omp-%Y%m%d-%H%M%S")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"Refusing to overwrite existing results: {out}")

    # The optional mask constrains the process. Placement inside it is left to the OS.
    os.environ.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE")
    exe = build_and_test()
    info = metadata()
    runtime = {k: os.environ.get(k) for k in ("OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_THREAD_LIMIT",
                                             "OMP_WAIT_POLICY", "GOMP_SPINCOUNT")}
    info.update(kernels=["serial", "openmp"], schedule="static", openmp_threads=args.threads,
                rounds=["forward", "reverse", "rotate_left_half_rounded_up"],
                cpu_order=order, runtime=runtime, reference="serial median for the same N and K")
    raw, summaries = [], []
    for size in SIZES:
        for width in WIDTHS:
            samples, results = compare(exe, size, width, order, args.threads)
            raw.extend(samples)
            summaries.extend(results)
    save_results(out, info, raw, summaries)


if __name__ == "__main__":
    main()
