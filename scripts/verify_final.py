"""Independently audit V2.0 SpMV measurements and empirical Roofline references."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        names = reader.fieldnames or []
        require(names and len(set(names)) == len(names), f"Missing or duplicate header in {path}")
        for row in reader:
            require(None not in row and None not in row.values(), f"Bad width at {path}:{reader.line_num}")
            yield row


def check(row, field, target, group, tol=6e-9):
    actual = float(row[field])
    require(math.isfinite(actual) and math.isclose(actual, target, abs_tol=tol, rel_tol=1e-10),
            f"{field} mismatch for {group}: {actual} vs {target}")


def timing(row, group, seen):
    run, sample = int(row["round"]), int(row["sample"])
    point = group, run, sample
    ms = float(row["elapsed_ms"])
    require(1 <= run <= 3 and 1 <= sample <= 9 and point not in seen
            and math.isfinite(ms) and ms > 0, f"Invalid or duplicate measurement {point}")
    seen.add(point)
    return ms


def references(folder):
    # (useful bytes, FLOPs, unit) per full invocation of each reference kernel.
    specs = {"triad": (12 * 2**25, 2 * 2**25, "GB/s"),
             "compute": (0, 8 * 12 * 8 * 2 * 2**23, "GFLOP/s")}
    # Triad repeats 512 blocks of 65536 inputs. Combine their checksum weights
    # by residue. The even number of compute iterations restores the 768 seeds.
    weights = [sum(1 + (r + j * 65536) % 31 for j in range(512)) for r in range(31)]
    sums = {"triad": sum((i % 256 + 1 + 1.5 * (i // 256 + 1)) * weights[i % 31] for i in range(65536)),
            "compute": sum((1 + i) * (1 + i % 31) for i in range(768))}
    rates, seen = defaultdict(list), set()
    for row in read(folder / "ceiling_samples.csv"):
        mode = row["mode"]
        ms = timing(row, mode, seen)
        size, ops, _ = specs[mode]
        require(int(row["threads"]) == 8 and int(row["bytes"]) == size and int(row["flops"]) == ops
                and float(row["checksum"]) == sums[mode], f"Invalid {mode} reference")
        rates[mode].append((size or ops) / (ms * 1e6))
    result = {}
    for row in read(folder / "ceilings.csv"):
        mode = row["mode"]
        require(mode not in result and len(rates[mode]) == int(row["samples"]) == 27 and int(row["threads"]) == 8
                and row["unit"] == specs[mode][2], f"Invalid or incomplete reference {mode}")
        result[mode] = median(rates[mode])
        check(row, "median_rate", result[mode], mode)
        check(row, "mad_rate", median(abs(x - result[mode]) for x in rates[mode]), mode)
    require(result.keys() == specs.keys(), "Missing reference")
    return result


def configurations():
    inputs = [(n, k, "uniform") for n in (4096, 65536, 262144, 1048576) for k in (4, 16, 64)]
    inputs += [(n, 16, pattern) for n in (65536, 262144) for pattern in ("clustered", "shuffled")]
    for n, k, pattern in inputs:
        methods = ["serial", "static", "dynamic", "nnz", "avx2_32"]
        if n <= 65536:
            methods.append("avx2_16")
        if pattern != "uniform":
            methods += ["nnz_" + m for m in methods if m.startswith("avx2")]
        count = len(methods)
        for i, method in enumerate(methods):
            # One-based positions in the original, reversed and rotated orders.
            positions = (i + 1, count - i, (i + count // 2) % count + 1)
            yield (n, k, pattern, method), positions


def group_key(row, size):
    return int(row[size]), int(row["per_row"]), row["pattern"], row["method"]


def check_configuration(row, group, *, raw):
    n, k, pattern, method = group
    kernel = "serial" if method == "serial" else "openmp"
    schedule = method if method in ("serial", "dynamic", "nnz") else "static"
    if method.startswith("nnz_"):
        schedule = "nnz"
    variant = "serial" if method == "serial" else "scalar32"
    covered = 0
    if "avx2" in method:
        variant = method.removeprefix("nnz_")
        # Nonuniform K=16 has n/8 rows of length 100 and the rest of length 4.
        covered = n * (k // 8 * 8) if pattern == "uniform" else n // 8 * 96
    require(row["kernel"] == kernel and row["schedule"] == schedule
            and int(row["threads"]) == (1 if kernel == "serial" else 8)
            and int(row["nnz"]) == n*k and int(row["vector_nnz"]) == covered
            and int(row["warmup"]) == 5 and int(row["seed"]) == 2026
            and int(row["repeat"]) == max(1, 2**25 // (n*k)), f"Invalid configuration {group}")
    if raw:
        require(int(row["cols"]) == n and row["variant"] == variant
                and int(row["chunk"]) == (128 if schedule == "dynamic" else 0),
                f"Invalid kernel parameters {group}")
    else:
        require(int(row["samples"]) == 27 and int(row["rounds"]) == 3, f"Invalid sample count {group}")
        check(row, "sparsity", 1 - k/n, group, 6e-13)
    return covered


def verify(folder):
    ref = references(folder)
    expected = dict(configurations())
    summary = list(read(folder / "summary.csv"))
    rows = {group_key(row, "size"): row for row in summary}
    require(len(rows) == len(summary) and rows.keys() == expected.keys(), "Invalid configuration set")
    times, setups, seen = defaultdict(list), defaultdict(dict), set()
    signatures = {}
    for r in read(folder / "samples.csv"):
        g = group_key(r, "rows")
        method = g[3]
        run, pos, repeat = int(r["round"]), int(r["position"]), int(r["repeat"])
        require(g in expected and 1 <= run <= 3 and pos == expected[g][run-1],
                f"Run position mismatch {g}")
        covered = check_configuration(r, g, raw=True)
        times[g].append(timing(r, g, seen) / repeat)
        pack, partition = float(r["pack_ms"]), float(r["partition_us"])
        require(0 <= pack < math.inf and 0 <= partition < math.inf and (method.endswith("_16") or not pack)
                and (method.startswith("nnz") or not partition)
                and setups[g].setdefault(run, (pos, pack, partition)) == (pos, pack, partition),
                f"Inconsistent process metadata {g}")

        family = g[:3], bool(covered)
        fields = ("checksum", "max_abs_error", "max_serial_diff")
        sig = tuple(float(r[f]) for f in fields)
        require(all(map(math.isfinite, sig))
                and sig[1] >= 0 and sig[2] >= 0 and (covered or not sig[2])
                and signatures.setdefault(family, sig) == sig == tuple(float(rows[g][f]) for f in fields),
                f"Numerical signature mismatch {g}")

    require(all(len(times[g]) == 27 for g in expected), "Incomplete SpMV measurements")
    med = {g: median(values) for g, values in times.items()}
    for g, row in rows.items():
        check_configuration(row, g, raw=False)
        n, k, _, method = g
        ms = med[g]
        bits = 16 if method.endswith("_16") else 32
        size = (4 + bits // 8) * n*k + 4 * (3*n + 1)
        intensity, perf = 2*n*k / size, 2*n*k / (ms*1e6)
        targets = dict(index_bits=bits, model_bytes=size,
                       median_ms=ms, mad_ms=median(abs(t-ms) for t in times[g]), intensity=intensity,
                       bandwidth_gbs=size/(ms*1e6), speedup_vs_serial=med[g[:3] + ("serial",)]/ms,
                       pack_ms=median(t[1] for t in setups[g].values()),
                       partition_us=median(t[2] for t in setups[g].values()))
        check(row, "gflops", perf, g, 5.1e-7)
        if method == "serial":
            require(all(row[f] == "" for f in ("speedup_vs_static", "roof_gflops", "roof_ratio")),
                    f"Serial row has parallel metrics {g}")
        else:
            targets["speedup_vs_static"] = med[g[:3] + ("static",)]/ms
            roof = min(ref["compute"], ref["triad"] * intensity)
            check(row, "roof_gflops", roof, g)
            check(row, "roof_ratio", perf / roof, g, 6e-9 + 5.1e-7 / roof)
        for field, target in targets.items():
            check(row, field, target, g)
    print(f"Verified {len(rows)} configurations, {len(seen)} samples and 54 reference measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        verify(args.folder)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, csv.Error) as exc:
        parser.error(str(exc))
