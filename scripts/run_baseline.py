"""Build, test and collect a reproducible V1.0 CPU baseline (standard library only)."""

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


def pin_cpu(cpu):
    """Limit just this runner and its benchmark children, after building and testing."""
    if cpu is None:
        return
    if not 0 <= cpu < (os.cpu_count() or 1):
        raise ValueError("Logical CPU number is out of range")
    if os.name == "nt":
        import ctypes
        if cpu >= 8 * ctypes.sizeof(ctypes.c_size_t):
            raise ValueError("This runner supports a single Windows processor group")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        current = ctypes.c_void_p(-1)  # Windows pseudo-handle for this process
        if not kernel.SetProcessAffinityMask(current, ctypes.c_size_t(1 << cpu)):
            raise ctypes.WinError(ctypes.get_last_error())
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    else:
        raise ValueError("CPU pinning unsupported on this system, omit --cpu")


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
    command = next(item["command"] for item in commands if Path(item["file"]).name == "sequential.c")
    flags = [s for s in command.split() if s.startswith(("-O", "-f", "-m", "-std=", "-D", "-W"))]
    sources = ("CMakeLists.txt", "src/sequential.c", "src/csr_input.c", "src/benchmark.c",
               "include/sequential.h", "include/csr_input.h", "scripts/run_baseline.py",
               "test/test_kernel.c", "test/test_input.c")
    hashes = {s: hashlib.sha256((ROOT / s).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for s in sources}
    versions = {name: subprocess.check_output([path, "--version"], text=True).splitlines()[0]
                for name, path in (("gcc", compiler), ("cmake", "cmake"), ("ninja", "ninja"))}
    return {"version": "V1.0", "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            **machine(), "python": platform.python_version(), **versions, "compiler_flags": flags,
            "kernel": "spmv_csr", "precision": "FP32", "threads": 1,
            "timer": "QueryPerformanceCounter" if os.name == "nt" else "CLOCK_MONOTONIC",
            "source_sha256_lf": hashes}


def measure(exe, size, width):
    repeat = max(1, ENTRIES_PER_SAMPLE // (size * width))
    args = [str(exe), "--size", str(size), "--per-row", str(width), "--seed", str(SEED),
            "--warmup", str(WARMUP), "--samples", str(SAMPLES), "--repeat", str(repeat), "--csv"]
    rows = list(csv.DictReader(subprocess.check_output(args, text=True).splitlines()))
    if len(rows) != SAMPLES:
        raise ValueError("Incomplete sample set")
    ms = []
    for index, row in enumerate(rows, start=1):
        actual = tuple(int(row[k]) for k in ("rows", "cols", "nnz", "warmup", "repeat", "sample"))
        if actual != (size, size, size * width, WARMUP, repeat, index):
            raise ValueError(f"Unexpected benchmark configuration: {actual}")
        elapsed = float(row["elapsed_ms"])
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid sample duration")
        ms.append(elapsed / repeat)
        row.update(seed=SEED, per_row=width)
    center = median(ms)
    mad = median(abs(t - center) for t in ms)
    summary = dict(size=size, per_row=width, nnz=size * width, sparsity=f"{1-width/size:.12f}",
                   seed=SEED, warmup=WARMUP, samples=SAMPLES, repeat=repeat,
                   median_ms=f"{center:.9f}", mad_ms=f"{mad:.9f}",
                   gflops=f"{2*size*width/(center*1e6):.6f}",
                   max_abs_error=rows[0]["max_abs_error"], checksum=rows[0]["checksum"])
    print(f"N={size:6d}  K={width:2d}  median={center:10.6f} ms  "
          f"MAD={mad:.6f} ms  {summary['gflops']} GFLOP/s", flush=True)
    return rows, summary


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New or empty directory for this run")
    parser.add_argument("--cpu", type=int, help="Optional logical CPU number, starting at zero")
    args = parser.parse_args()
    out = args.output or ROOT / "build" / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"Refusing to overwrite existing results: {out}")
    exe = build_and_test()
    pin_cpu(args.cpu)
    info = metadata()
    info["logical_cpu"] = args.cpu
    raw, summaries = [], []
    for size in SIZES:
        for width in WIDTHS:
            rows, summary = measure(exe, size, width)
            raw.extend(rows)
            summaries.append(summary)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "samples.csv", raw)
    write_csv(out / "summary.csv", summaries)
    with (out / "environment.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"Validated {len(summaries)} matrices, saved {len(raw)} samples to {out}")


if __name__ == "__main__":
    main()
