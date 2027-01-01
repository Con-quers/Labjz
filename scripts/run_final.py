"""Measure CPU roofs and matched SpMV workloads. No previous timings are imported."""

import argparse
import csv
from datetime import datetime
import math
import os
from pathlib import Path
from statistics import median
import subprocess

from run_baseline import (ROOT, build_and_test, measure, metadata, save_results,
                          set_cpus, summarize, write_csv)
from verify_final import verify

CASES = [(n, k, "uniform") for n in (4096, 65536, 262144, 1048576) for k in (4, 16, 64)]
CASES += [(n, 16, pattern) for n in (65536, 262144) for pattern in ("clustered", "shuffled")]
THREADS = 8
ROUNDS = 3


def methods(n, pattern):
    names = ["serial", "static", "dynamic", "nnz", "avx2_32"]
    if n <= 65536:
        names.append("avx2_16")
    if pattern != "uniform":
        names.append("nnz_avx2_32")
        if n <= 65536:
            names.append("nnz_avx2_16")
    return names


def order(names, run):
    if run == 1:
        return names
    if run == 2:
        return names[::-1]
    pivot = (len(names) + 1) // 2
    return names[pivot:] + names[:pivot]


def calibrate(exe, cpus, run):
    if cpus:
        set_cpus(cpus)
    bench = exe.with_name("roof_bench" + exe.suffix)
    records = []
    for mode in order(["triad", "compute"], run):
        cmd = [str(bench), "--mode", mode, "--threads", str(THREADS),
               "--samples", "9", "--warmup", "3", "--csv"]
        batch = list(csv.DictReader(subprocess.check_output(cmd, text=True).splitlines()))
        if len(batch) != 9:
            raise ValueError("Missing reference samples")
        for s, row in enumerate(batch, 1):
            if row["mode"] != mode or int(row["threads"]) != THREADS or int(row["sample"]) != s:
                raise ValueError("Unexpected reference configuration")
            row.update(round=run)
        records.extend(batch)
    return records


def reference_rates(records):
    rates, table = {}, []
    for mode, field, unit in (("triad", "bytes", "GB/s"), ("compute", "flops", "GFLOP/s")):
        series = [float(r[field]) / (float(r["elapsed_ms"]) * 1e6)
                  for r in records if r["mode"] == mode]
        if not all(math.isfinite(v) and v > 0 for v in series):
            raise ValueError("Invalid reference rate")
        rates[mode] = value = median(series)
        mad = median(abs(v - value) for v in series)
        table.append(dict(mode=mode, threads=THREADS, samples=len(series), unit=unit,
                          median_rate=f"{value:.12f}", mad_rate=f"{mad:.12f}"))
        print(f"{mode}: {value:.3f} {unit} (MAD {mad:.3f})")
    return rates, table


def collect(exe, cpus, n, k, pattern, run):
    samples = []
    for pos, name in enumerate(order(methods(n, pattern), run), 1):
        threads = None if name == "serial" else THREADS
        if cpus:
            set_cpus(cpus[:threads or 1])
        variant = name.removeprefix("nnz_") if "avx2" in name else None
        schedule = "nnz" if name.startswith("nnz") else "dynamic" if name == "dynamic" else None
        rows = measure(exe, n, k, threads, pattern=pattern, schedule=schedule, variant=variant,
                       chunk=128 if name == "dynamic" else None)
        for row in rows:
            row.update(method=name, round=run, position=pos)
        samples.extend(rows)
    return samples


def aggregate(groups, rates):
    table = []
    ms = {key: median(float(r["elapsed_ms"]) / int(r["repeat"]) for r in rows)
          for key, rows in groups.items()}
    for (n, k, pattern, name), batch in groups.items():
        first = batch[0]
        row = summarize(batch)
        t = ms[n, k, pattern, name]
        bits = 16 if name.endswith("_16") else 32
        # One pass over CSR, one read of x and one write of y; no RFO or cache-line rounding.
        size = (4 + bits // 8) * n * k + 4 * (3 * n + 1)
        intensity = 2 * n * k / size
        roof = min(rates["compute"], rates["triad"] * intensity)
        perf = 2 * n * k / (t * 1e6)
        parallel = name != "serial"
        # Setup columns repeat within a process. Take exactly one observation per round.
        costs = [r for r in batch if int(r["sample"]) == 1]
        pack = median(float(r["pack_ms"]) for r in costs)
        plan = median(float(r["partition_us"]) for r in costs)
        row.update(pattern=pattern, method=name, schedule=first["schedule"], index_bits=bits,
                   rounds=ROUNDS, vector_nnz=first["vector_nnz"], max_serial_diff=first["max_serial_diff"],
                   pack_ms=f"{pack:.9f}", partition_us=f"{plan:.9f}",
                   speedup_vs_serial=f"{ms[n,k,pattern,'serial']/t:.10f}",
                   speedup_vs_static=f"{ms[n,k,pattern,'static']/t:.10f}" if parallel else "",
                   model_bytes=size, bandwidth_gbs=f"{size/(t*1e6):.10f}", intensity=f"{intensity:.12f}",
                   roof_gflops=f"{roof:.10f}" if parallel else "",
                   roof_ratio=f"{perf/roof:.10f}" if parallel else "")
        table.append(row)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New or empty directory")
    parser.add_argument("--cpu-order", type=int, nargs=THREADS, help="Logical CPUs, first used for serial")
    args = parser.parse_args()
    cpus = args.cpu_order
    if cpus and (len(set(cpus)) != THREADS or min(cpus) < 0 or max(cpus) >= (os.cpu_count() or 1)):
        parser.error("Supply eight distinct valid logical CPU IDs")
    out = args.output or ROOT / "build" / "runs" / datetime.now().strftime("final-%Y%m%d-%H%M%S")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"Refusing to overwrite existing results: {out}")
    os.environ.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE")
    exe = build_and_test()
    if subprocess.check_output([exe, "--has-avx2"], text=True).strip() != "yes":
        parser.error("The final comparison requires an AVX2 build and CPU")
    info = metadata()
    info.update(cpu_order=cpus, openmp_threads=THREADS, cases=CASES, rounds=ROUNDS, dynamic_chunk=128,
                avx2_available=True, runtime={k: os.environ.get(k) for k in
                ("OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_THREAD_LIMIT", "OMP_WAIT_POLICY", "GOMP_SPINCOUNT")},
                calibration=dict(warmup=3, samples=9, triad_elements=2**25, compute_iterations=2**23,
                                 compute_chains=12, lanes=8, fma=False),
                bandwidth_model="CSR once + x once + y once (logical bytes, not DRAM counters)",
                roof_model="min(median FP32 compute, median triad GB/s * 2*nnz/model_bytes)")
    groups = {(n, k, pattern, m): [] for n, k, pattern in CASES for m in methods(n, pattern)}
    raw, refs = [], []
    for run in range(1, ROUNDS+1):
        refs.extend(calibrate(exe, cpus, run))
        for n, k, pattern in order(CASES, run):
            print(f"Round {run}/{ROUNDS}: {pattern} N={n} K={k}", flush=True)
            batch = collect(exe, cpus, n, k, pattern, run)
            for r in batch:
                groups[n,k,pattern,r["method"]].append(r)
            raw.extend(batch)
    rates, ceilings = reference_rates(refs)
    table = aggregate(groups, rates)
    info.update(finished_at=datetime.now().astimezone().isoformat(timespec="seconds"))
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "ceiling_samples.csv", refs)
    write_csv(out / "ceilings.csv", ceilings)
    save_results(out, info, raw, table)
    verify(out)


if __name__ == "__main__":
    main()
