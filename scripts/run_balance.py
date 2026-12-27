"""Measure CSR load balancing with fixed-size teams and matched matrix inputs."""

import argparse
from datetime import datetime
import math
import os
from pathlib import Path
from statistics import median

from run_baseline import (ROOT, build_and_test, measure, metadata, save_results,
                          set_cpus, summarize, write_csv)

CASES = [(n, k) for n in (65536, 262144) for k in (16, 64)]
PATTERNS = ("uniform", "clustered", "shuffled")
POLICIES = ("static", "dynamic", "nnz")


def sequences(counts):
    """Rotate the three strategies within each team, and move the serial control."""
    for r in range(3):
        policies = POLICIES[r:] + POLICIES[:r]
        teams = counts[::-1] if r == 1 else counts
        order = [(p, name) for p in teams for name in policies]
        order.insert((0, len(order), len(order) // 2)[r], (1, "serial"))
        yield order


def extract_probe(batch, run, position):
    # The executable returns the same post-timing probe on every sample line.
    # Store it once per process, not as nine independent observations.
    first = batch[0]
    counts = {row.pop("probe_nnz") for row in batch}
    costs = {row.pop("partition_us") for row in batch}
    if len(counts) != 1 or len(costs) != 1:
        raise ValueError("Inconsistent probe metadata")
    counts = counts.pop()
    cost = float(costs.pop())
    work = [int(x) for x in counts.split("|")]
    p, nnz = int(first["threads"]), int(first["nnz"])
    if len(work) != p or min(work) < 0 or sum(work) != nnz:
        raise ValueError("Incorrect worker counts")
    if not math.isfinite(cost) or cost < 0 or (first["schedule"] != "nnz" and cost):
        raise ValueError("Invalid setup duration")
    return dict(size=first["rows"], per_row=first["per_row"], nnz=nnz,
                pattern=first["pattern"], threads=p, schedule=first["schedule"],
                chunk=first["chunk"], round=run, position=position, worker_nnz=counts,
                max_to_mean=max(work) * p / nnz, partition_us=cost)


def compare(exe, n, k, pattern, counts, cpus, chunk):
    modes = [(1, "serial")] + [(p, s) for p in counts for s in POLICIES]
    batches = {mode: [] for mode in modes}
    probes = {mode: [] for mode in modes}
    raw, observations = [], []
    for r, order in enumerate(sequences(counts), 1):
        for pos, (p, schedule) in enumerate(order, 1):
            if cpus:
                set_cpus(cpus[:p])
            serial = schedule == "serial"
            block = chunk if schedule == "dynamic" else None
            rows = measure(exe, n, k, None if serial else p, pattern=pattern,
                           schedule=None if serial else schedule, chunk=block)
            if any(int(row["chunk"]) != (block or 0) for row in rows):
                raise ValueError("Unexpected dynamic chunk size")
            probe = extract_probe(rows, r, pos)
            probes[p, schedule].append(probe)
            observations.append(probe)
            for row in rows:
                row.update(round=r, position=pos)
            batches[p, schedule].extend(rows)
            raw.extend(rows)

    if len({(s["checksum"], s["max_abs_error"]) for s in raw}) != 1:
        raise ValueError(f"Inconsistent results for {pattern}, N={n}, K={k}")
    table = {mode: summarize(batches[mode]) for mode in modes}
    serial_ms = float(table[1, "serial"]["median_ms"])
    for (p, name), row in table.items():
        checks = probes[p, name]
        ms = float(row["median_ms"])
        static = None if name == "serial" else float(table[p, "static"]["median_ms"])
        setup = median(probe["partition_us"] for probe in checks)
        row.update(pattern=pattern, schedule=name, chunk=checks[0]["chunk"], rounds=len(checks),
                   speedup_vs_serial=f"{serial_ms/ms:.8f}", efficiency=f"{serial_ms/ms/p:.8f}",
                   speedup_vs_static="" if static is None else f"{static/ms:.8f}",
                   max_to_mean=f"{median(probe['max_to_mean'] for probe in checks):.8f}",
                   partition_us=f"{setup:.9f}",
                   estimated_first_ms=f"{ms + setup/1000:.12f}")
    return raw, list(table.values()), observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New or empty result directory")
    parser.add_argument("--threads", type=int, nargs="+", default=[4, 8],
                        help="OpenMP team sizes, plus an automatic serial control")
    parser.add_argument("--chunk", type=int, default=128, help="Rows per dynamic work unit")
    parser.add_argument("--cpu-order", type=int, nargs="+", help="First p CPUs for each p-thread run")
    args = parser.parse_args()
    cpus, counts = args.cpu_order, args.threads
    if len(set(counts)) != len(counts) or not 1 <= min(counts) <= max(counts) <= 256:
        parser.error("Provide distinct thread counts in 1..256")
    if cpus and (len(set(cpus)) != len(cpus) or len(cpus) < max(counts)
                 or min(cpus) < 0 or max(cpus) >= (os.cpu_count() or 1)):
        parser.error("Provide enough distinct, valid CPU IDs for the largest team")
    if not 1 <= args.chunk <= 16777216:
        parser.error("Invalid dynamic chunk size")
    out = args.output or ROOT / "build" / "runs" / datetime.now().strftime("balance-%Y%m%d-%H%M%S")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"Refusing to overwrite existing results: {out}")

    os.environ.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE")
    exe = build_and_test()
    info = metadata()
    runtime = {k: os.environ.get(k) for k in ("OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_THREAD_LIMIT",
                                             "OMP_WAIT_POLICY", "GOMP_SPINCOUNT")}
    info.update(cpu_order=cpus, runtime=runtime, openmp_threads=counts, dynamic_chunk=args.chunk,
                patterns=PATTERNS, cases=CASES, rounds=list(sequences(counts)),
                reference="static median for identical size, width, pattern and team",
                probe="one additional untimed SpMV per process", partition_trials=1024)
    raw, summary, probes = [], [], []
    for n, k in CASES:
        for pattern in PATTERNS:
            print(f"Measuring {pattern}: N={n}, K={k}", flush=True)
            rows, grouped, loads = compare(exe, n, k, pattern, counts, cpus, args.chunk)
            raw.extend(rows)
            summary.extend(grouped)
            probes.extend(loads)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "workloads.csv", probes)
    save_results(out, info, raw, summary)


if __name__ == "__main__":
    main()
