"""Compare scalar and AVX2 row kernels, with and without 16-bit column indices."""

import argparse
from datetime import datetime
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess

from run_baseline import (ROOT, SIZES, WIDTHS, build_and_test, measure, metadata,
                          save_results, set_cpus, summarize, write_csv)

TEAMS = (1, 8)
VARIANTS = ("scalar32", "avx2_32", "scalar16", "avx2_16")
# Each variant occupies each position once in a team. On wide matrices
# filtering to the first two variants leaves two runs in each order.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))


def sequences(n, teams):
    width = 4 if n <= 65536 else 2
    for i, indices in enumerate(ORDERS):
        order = [(p, VARIANTS[j]) for p in (teams if i % 2 == 0 else teams[::-1])
                 for j in indices if j < width]
        pos = (0, len(order), width, len(order) - width)[i]
        order.insert(pos, (1, "serial"))
        yield order


def check_run(batch, size, width, variant):
    """Separately check metadata shared across the nine samples of one process."""
    fields = ("pack_ms", "checksum", "max_abs_error", "max_serial_diff", "vector_nnz")
    if len({tuple(r[f] for f in fields) for r in batch}) != 1:
        raise ValueError("Inconsistent process metadata")
    row = batch[0]
    packed, vector = variant.endswith("16"), variant.startswith("avx2")
    cost = float(row["pack_ms"])
    if not all(math.isfinite(float(row[f])) for f in fields) or cost < 0 or (not packed and cost):
        raise ValueError("Invalid timing or numerical result")
    covered = size * (width // 8 * 8) if vector else 0
    if int(row["vector_nnz"]) != covered or (not covered and float(row["max_serial_diff"])):
        raise ValueError("Incorrect AVX2 coverage or non-exact scalar result")
    for item in batch:
        for key in ("probe_nnz", "partition_us", "chunk", "pack_ms"):
            del item[key]
    return cost


def compare(exe, n, k, teams, cpus):
    raw, runs = [], []
    groups, costs, signatures = {}, {}, {}
    for run, order in enumerate(sequences(n, teams), 1):
        for position, (p, variant) in enumerate(order, 1):
            serial = variant == "serial"
            if cpus:
                set_cpus(cpus[:p])
            batch = measure(exe, n, k, None if serial else p,
                            variant=None if serial else variant)
            cost = check_run(batch, n, k, variant)
            first = batch[0]
            # Packing and team size cannot change the arithmetic within a row.
            family = "avx2" if int(first["vector_nnz"]) else "scalar"
            sig = tuple(first[f] for f in ("checksum", "max_abs_error", "max_serial_diff"))
            if signatures.setdefault(family, sig) != sig:
                raise ValueError(f"Different results within {family} for N={n}, K={k}")
            for row in batch:
                row.update(round=run, position=position)
            groups.setdefault((p, variant), []).extend(batch)
            costs.setdefault((p, variant), []).append(cost)
            raw.extend(batch)
            runs.append(dict(size=n, per_row=k, threads=p, variant=variant, round=run,
                             position=position, pack_ms=f"{cost:.9f}"))

    table = {key: summarize(batch) for key, batch in groups.items()}
    serial_ms = float(table[1, "serial"]["median_ms"])
    for (p, variant), row in table.items():
        first = groups[p, variant][0]
        ms = float(row["median_ms"])
        base = float(table[p, "scalar32"]["median_ms"]) if variant != "serial" else None
        packed = variant.endswith("16")
        cost = median(costs[p, variant])
        # Count only arrays traversed by the timed kernel, not allocator overhead,
        # the validation copy or any assumed cache-line transfers for x and y.
        index_bytes = 2 if packed else 4
        csr_bytes = (4 + index_bytes) * n * k + 4 * (n + 1)
        break_even, vs_wide = "", ""
        if packed:
            wide = float(table[p, variant[:-2] + "32"]["median_ms"])
            vs_wide = f"{wide/ms:.8f}"
            if wide > ms:
                break_even = max(1, math.ceil(cost / (wide - ms)))
        row.update(pattern="uniform", variant=variant, index_bits=index_bytes*8,
                   schedule=first["schedule"], rounds=len(ORDERS), vector_nnz=first["vector_nnz"],
                   max_serial_diff=first["max_serial_diff"], pack_ms=f"{cost:.9f}",
                   csr_bytes=csr_bytes, csr_gbps=f"{csr_bytes / (ms * 1e6):.6f}",
                   speedup_vs_serial=f"{serial_ms/ms:.8f}",
                   speedup_vs_scalar32=f"{base/ms:.8f}" if base is not None else "",
                   speedup_vs_same_kernel32=vs_wide, packing_break_even_calls=break_even)
    return raw, list(table.values()), runs


def instruction_counts(exe):
    """Optional evidence of instructions in the binary, not runtime event counts."""
    if not shutil.which("objdump"):
        return None
    result = subprocess.run(["objdump", "-d", str(exe)], capture_output=True)
    if result.returncode:
        return None
    return {op: result.stdout.lower().count(op.encode()) for op in ("vgatherdps", "vpmovzxwd")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New or empty output directory")
    parser.add_argument("--threads", type=int, nargs="+", default=list(TEAMS),
                        help="OpenMP team sizes (default 1 8), plus serial control")
    parser.add_argument("--cpu-order", type=int, nargs="+", help="First p CPUs for each p-thread run")
    args = parser.parse_args()
    cpus, teams = args.cpu_order, args.threads
    if len(set(teams)) != len(teams) or not 1 <= min(teams) <= max(teams) <= 256:
        parser.error("Use distinct thread counts between 1 and 256")
    if cpus and (len(set(cpus)) != len(cpus) or min(cpus) < 0 or
                 max(cpus) >= (os.cpu_count() or 1) or len(cpus) < max(teams)):
        parser.error("Supply enough distinct logical CPU IDs for the largest team")
    out = args.output or ROOT / "build" / "runs" / datetime.now().strftime("simd-%Y%m%d-%H%M%S")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"Refusing to overwrite existing results: {out}")

    os.environ.update(OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE")
    exe = build_and_test()
    if subprocess.check_output([exe, "--has-avx2"], text=True).strip() != "yes":
        parser.error("The full comparison needs AVX2. Scalar variants remain available in spmv_bench.")
    info = metadata()
    settings = ("OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_THREAD_LIMIT", "OMP_WAIT_POLICY", "GOMP_SPINCOUNT")
    info.update(cpu_order=cpus, runtime={k: os.environ.get(k) for k in settings},
                openmp_threads=teams, sizes=SIZES, widths=WIDTHS,
                rounds={str(n): list(sequences(n, teams)) for n in SIZES},
                avx2_available=True, binary_instruction_counts=instruction_counts(exe),
                avx2_target="target(avx2) on vector functions only",
                reference="static scalar32 at the same thread count on the same matrix",
                csr_gbps="logical CSR array bytes per second / 1e9, excluding x and y",
                packing="one allocation and conversion per packed process before warmup")
    raw, summary, runs = [], [], []
    for n in SIZES:
        for k in WIDTHS:
            print(f"Measuring N={n}, K={k}", flush=True)
            samples, rows, processes = compare(exe, n, k, teams, cpus)
            raw.extend(samples)
            summary.extend(rows)
            runs.extend(processes)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "runs.csv", runs)
    save_results(out, info, raw, summary)


if __name__ == "__main__":
    main()
