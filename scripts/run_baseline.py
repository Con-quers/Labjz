"""Build, test and measure serial CSR. Shared helpers for the OpenMP comparison."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "release"
SEED, WARMUP, SAMPLES = 2026, 5, 9
SIZES = (4096, 65536, 262144)
WIDTHS = (4, 16, 64)
# Batching avoids timing a single microsecond-scale call on small inputs.
ENTRIES_PER_SAMPLE = 32 * 1024 * 1024


def build_and_test():
    subprocess.run(["cmake", "-S", str(ROOT), "-B", str(BUILD), "-G", "Ninja",
                    "-DCMAKE_C_COMPILER=gcc", "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DBUILD_TESTING=ON"], check=True)
    subprocess.run(["cmake", "--build", str(BUILD)], check=True)
    subprocess.run(["ctest", "--output-on-failure"], cwd=BUILD, check=True)
    return BUILD / ("spmv_bench.exe" if os.name == "nt" else "spmv_bench")


def set_cpus(cpus):
    """Limit the runner and its subsequent benchmark children to a CPU set."""
    if cpus is None:
        return
    if not cpus or any(not 0 <= cpu < (os.cpu_count() or 1) for cpu in cpus):
        raise ValueError("Logical CPU number is out of range")
    if os.name == "nt":
        import ctypes
        if max(cpus) >= 8 * ctypes.sizeof(ctypes.c_size_t):
            raise ValueError("This runner supports a single Windows processor group")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        current = ctypes.c_void_p(-1)  # Windows pseudo-handle for this process
        mask = sum(1 << cpu for cpu in set(cpus))
        if not kernel.SetProcessAffinityMask(current, ctypes.c_size_t(mask)):
            raise ctypes.WinError(ctypes.get_last_error())
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpus))
        if os.sched_getaffinity(0) != set(cpus):
            raise RuntimeError("The OS could not apply the full requested CPU set")
    else:
        raise ValueError("CPU pinning unsupported on this system, omit affinity options")


def machine():
    cpu, ram = platform.processor(), None
    if os.name == "nt":
        import ctypes
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        # MEMORYSTATUSEX contains two DWORDs followed by seven 64-bit counters.
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                        ("total_phys", ctypes.c_uint64), ("other", ctypes.c_uint64 * 6)]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            ram = status.total_phys
    elif Path("/proc/cpuinfo").is_file():
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((s.split(":", 1)[1].strip() for s in lines if s.startswith("model name")), cpu)
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {"os": platform.system(), "os_version": platform.version(), "arch": platform.machine(),
            "cpu": cpu, "logical_cpus": os.cpu_count(), "memory_bytes": ram}


def metadata():
    cache = (BUILD / "CMakeCache.txt").read_text(encoding="utf-8").splitlines()
    compiler = next(line.split("=", 1)[1] for line in cache if line.startswith("CMAKE_C_COMPILER:"))
    commands = json.loads((BUILD / "compile_commands.json").read_text(encoding="utf-8"))

    def flags(source):
        command = next(item["command"] for item in commands if Path(item["file"]).name == source)
        return [s for s in command.split() if s.startswith(("-O", "-f", "-m", "-std=", "-D", "-W"))]

    sources = ("CMakeLists.txt", "src/sequential.c", "src/csr_input.c", "src/benchmark.c",
               "include/sequential.h", "include/csr_input.h", "scripts/run_baseline.py",
               "test/test_kernel.c", "test/test_input.c", "test/test_openmp.c",
               "src/spmv_omp.c", "include/spmv_omp.h", "scripts/run_openmp.py",
               "src/spmv_balance.c", "include/spmv_balance.h", "test/test_balance.c",
               "scripts/run_balance.py", "include/spmv_simd.h", "src/spmv_simd.c",
               "test/test_simd.c", "scripts/run_simd.py",
               "src/roof_bench.c", "scripts/run_final.py")
    hashes = {s: hashlib.sha256((ROOT / s).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for s in sources}
    versions = {name: subprocess.check_output([path, "--version"], text=True).splitlines()[0]
                for name, path in (("gcc", compiler), ("cmake", "cmake"), ("ninja", "ninja"))}
    return {"version": "V2.0", "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            **machine(), "python": platform.python_version(), **versions,
            "compiler_flags": flags("sequential.c"), "openmp_flags": flags("spmv_omp.c"),
            "balance_flags": flags("spmv_balance.c"),
            "simd_flags": flags("spmv_simd.c"),
            "reference_flags": flags("roof_bench.c"),
            "precision": "FP32",
            "timer": "QueryPerformanceCounter" if os.name == "nt" else "CLOCK_MONOTONIC",
            "source_sha256_lf": hashes}


def measure(exe, size, width, threads=None, *, pattern="uniform", schedule=None, chunk=None,
            variant=None):
    repeat = max(1, ENTRIES_PER_SAMPLE // (size * width))
    args = [str(exe), "--size", str(size), "--per-row", str(width), "--seed", str(SEED),
            "--warmup", str(WARMUP), "--samples", str(SAMPLES), "--repeat", str(repeat), "--csv"]
    kernel = "serial" if threads is None else "openmp"
    args.extend(["--pattern", pattern])
    if threads is not None:
        args.extend(["--threads", str(threads)])
    if schedule is not None:
        args.extend(["--schedule", schedule])
    if chunk is not None:
        args.extend(["--chunk", str(chunk)])
    if variant is not None:
        args.extend(["--variant", variant])
    expected = schedule or ("serial" if threads is None else "static")
    rows = list(csv.DictReader(subprocess.check_output(args, text=True).splitlines()))
    if len(rows) != SAMPLES:
        raise ValueError("Incomplete sample set")
    for index, row in enumerate(rows, start=1):
        actual = tuple(int(row[k]) for k in ("rows", "cols", "nnz", "warmup", "repeat", "sample"))
        if actual != (size, size, size * width, WARMUP, repeat, index):
            raise ValueError(f"Unexpected benchmark configuration: {actual}")
        if row["kernel"] != kernel or int(row["threads"]) != (threads or 1):
            raise ValueError("Unexpected kernel or team size")
        if row["pattern"] != pattern or row["schedule"] != expected:
            raise ValueError("Unexpected matrix pattern or schedule")
        if row["variant"] != (variant or ("serial" if threads is None else "scalar32")):
            raise ValueError("Unexpected compute variant")
        elapsed = float(row["elapsed_ms"])
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid sample duration")
        row.update(seed=SEED, per_row=width)
    return rows


def summarize(rows):
    """Aggregate per-call times for one kernel, team size and matrix."""
    first = rows[0]
    size, width = int(first["rows"]), int(first["per_row"])
    ms = [float(row["elapsed_ms"]) / int(row["repeat"]) for row in rows]
    center = median(ms)
    mad = median(abs(t - center) for t in ms)
    summary = dict(kernel=first["kernel"], threads=int(first["threads"]), size=size, per_row=width,
                   nnz=size * width, sparsity=f"{1-width/size:.12f}",
                   seed=SEED, warmup=WARMUP, samples=len(rows), repeat=int(first["repeat"]),
                   median_ms=f"{center:.12f}", mad_ms=f"{mad:.12f}",
                   gflops=f"{2*size*width/(center*1e6):.6f}",
                   max_abs_error=rows[0]["max_abs_error"], checksum=rows[0]["checksum"])
    label = first['variant'] if first['schedule'] == 'static' else first['schedule']
    print(f"{first['pattern']:9s} {label:8s} p={summary['threads']:2d} "
          f"N={size:6d} K={width:2d} median={center:10.6f} ms  "
          f"MAD={mad:.6f} ms  {summary['gflops']} GFLOP/s", flush=True)
    return summary


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_results(out, info, raw, summaries):
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "samples.csv", raw)
    write_csv(out / "summary.csv", summaries)
    with (out / "environment.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Validated {len(summaries)} configurations, saved {len(raw)} samples to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New or empty directory for this run")
    parser.add_argument("--cpu", type=int, help="Optional logical CPU number, starting at zero")
    args = parser.parse_args()
    out = args.output or ROOT / "build" / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"Refusing to overwrite existing results: {out}")
    exe = build_and_test()
    set_cpus([args.cpu] if args.cpu is not None else None)
    info = metadata()
    info.update(kernel="spmv_csr", threads=1, logical_cpu=args.cpu)
    raw, summaries = [], []
    for size in SIZES:
        for width in WIDTHS:
            rows = measure(exe, size, width)
            raw.extend(rows)
            summaries.append(summarize(rows))
    save_results(out, info, raw, summaries)


if __name__ == "__main__":
    main()
