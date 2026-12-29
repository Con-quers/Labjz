"""Recompute a V1.3 summary from the recorded batches and one-time conversion costs."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median


def verify(folder):
    def read(name):
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def key(r):
        return (int(r.get("size") or r["rows"]), int(r["per_row"]), int(r["threads"]), r["variant"])

    def require(test, message):
        if not test:
            raise ValueError(message)

    info = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    require(info["version"] == "V1.3", "Expected V1.3 data")
    raw, runs, summary = map(read, ("samples.csv", "runs.csv", "summary.csv"))
    rows = {key(r): r for r in summary}
    times, costs, signatures = defaultdict(list), defaultdict(list), {}
    expected = set()
    for n in info["sizes"]:
        for k in info["widths"]:
            expected.add((n, k, 1, "serial"))
            for p in info["openmp_threads"]:
                for variant in ("scalar32", "avx2_32", "scalar16", "avx2_16"):
                    if n <= 65536 or variant.endswith("32"):
                        expected.add((n, k, p, variant))
    require(len(rows) == len(summary) and rows.keys() == expected, "Missing or repeated configurations")

    # Use recorded process positions to detect omissions, duplicates and mismatched joins.
    for records, timed in ((runs, False), (raw, True)):
        seen = set()
        for r in records:
            group = key(r)
            n, k, p, v = group
            i, j = int(r["round"]), int(r["position"])
            order = info["rounds"][str(n)]
            require(group in expected and 1 <= i <= 4 and 1 <= j <= len(order[i-1])
                    and order[i-1][j-1] == [p, v], f"Run order mismatch {group}")
            sample = int(r["sample"]) if timed else 1
            point = group, i, sample
            require(1 <= sample <= (9 if timed else 1) and point not in seen, f"Invalid record {point}")
            seen.add(point)
            if not timed:
                cost = float(r["pack_ms"])
                require(math.isfinite(cost) and cost >= 0 and (v.endswith("16") or not cost),
                        f"Invalid conversion time {group}")
                costs[group].append(cost)
                continue
            repeat, elapsed = int(r["repeat"]), float(r["elapsed_ms"])
            require(repeat == max(1, 2**25 // (n*k)) and math.isfinite(elapsed) and elapsed > 0
                    and int(r["nnz"]) == n*k and int(r["cols"]) == n and int(r["warmup"]) == 5
                    and int(r["seed"]) == 2026 and r["pattern"] == "uniform", f"Invalid sample {point}")
            times[group].append(elapsed / repeat)
            covered = n * (k // 8 * 8) if v.startswith("avx2") else 0
            family = n, k, bool(covered)
            fields = ("checksum", "max_abs_error", "max_serial_diff")
            sig = tuple(r[f] for f in fields)
            require(sig == signatures.setdefault(family, sig) == tuple(rows[group][f] for f in fields)
                    and all(math.isfinite(float(x)) for x in sig)
                    and (covered or float(sig[-1]) == 0)
                    and int(r["vector_nnz"]) == int(rows[group]["vector_nnz"]) == covered,
                    f"Numerical check mismatch {point}")

    require(all(len(times[g]) == 36 and len(costs[g]) == 4 for g in expected), "Incomplete measurements")
    med = {g: median(values) for g, values in times.items()}
    for g, row in rows.items():
        n, k, p, v = g
        ms, cost = med[g], median(costs[g])
        packed = v.endswith("16")
        size = (6 if packed else 8) * n * k + 4 * (n + 1)
        targets = dict(median_ms=ms, mad_ms=median(abs(t-ms) for t in times[g]),
                       pack_ms=cost, gflops=2*n*k/(ms*1e6), csr_bytes=size,
                       csr_gbps=size/(ms*1e6), speedup_vs_serial=med[n,k,1,"serial"]/ms,
                       index_bits=16 if packed else 32, nnz=n*k, samples=36, rounds=4)
        # Ratios and the integer break-even estimate use the published precision.
        published = round(ms, 12)
        if v != "serial":
            targets["speedup_vs_scalar32"] = round(med[n, k, p, "scalar32"], 12) / published
        calls = ""
        if packed:
            wide = round(med[n, k, p, "scalar32" if v == "scalar16" else "avx2_32"], 12)
            targets["speedup_vs_same_kernel32"] = wide / published
            if wide > published:
                calls = str(max(1, math.ceil(cost / (wide - published))))
        require(row["packing_break_even_calls"] == calls, f"Conversion break-even mismatch {g}")
        for name, value in targets.items():
            tol = 5.1e-7 if name in ("gflops", "csr_gbps") else 6e-9 if name.startswith("speedup") else 1e-9
            require(math.isclose(float(row[name]), value, abs_tol=tol, rel_tol=0), f"{name} mismatch {g}")
    print(f"Verified {len(summary)} configurations, {len(runs)} processes, {len(raw)} samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        verify(args.folder)
    except (OSError, ValueError, KeyError, IndexError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
