"""Render the V1.1 OpenMP speedup curves from a measurement summary."""

import argparse
import csv
import math
import os
from pathlib import Path

SIZES = (4096, 65536, 262144)
THREADS = (1, 2, 4, 8, 16, 32)
STYLES = {4: ("#0065B3", "o"), 16: ("#DC6300", "s"), 64: ("#008372", "^")}


def read_speedups(path):
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["kernel"] == "serial":
                continue
            n, k, p = (int(row[field]) for field in ("size", "per_row", "threads"))
            if row["kernel"] != "openmp" or n not in SIZES or k not in STYLES or p not in THREADS:
                raise ValueError(f"Unexpected configuration N={n}, K={k}, threads={p}")
            speedup = float(row["speedup"])
            if not math.isfinite(speedup) or speedup <= 0 or (n, k, p) in data:
                raise ValueError(f"Invalid or repeated measurement N={n}, K={k}, threads={p}")
            data[n, k, p] = speedup
    for n in SIZES:
        for k in STYLES:
            for p in THREADS:
                if (n, k, p) not in data:
                    raise ValueError(f"Missing measurement N={n}, K={k}, threads={p}")
    return data


def plot(data, output):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "build/.mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    zh = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts), None)
    plt.rcParams.update({"font.family": zh or "DejaVu Sans", "font.size": 11,
                         "text.color": "#183149", "axes.labelcolor": "#384D62"})
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.3), sharey=True)
    fig.subplots_adjust(left=.065, right=.98, bottom=.165, top=.718, wspace=.13)
    title = "OpenMP 稀疏矩阵向量乘法加速比" if zh else "OpenMP speedup for CSR SpMV"
    note = ("N 为方阵阶数，K 为每行非零元数。虚线表示串行基线。" if zh else
            "N = matrix order, K = nonzeros per row. Dashed line = serial baseline.")
    fig.text(.065, .905, title, fontsize=19, weight="bold")
    fig.text(.065, .836, note, fontsize=11, color="#50677A")
    x = range(len(THREADS))
    for ax, n in zip(axes, SIZES):
        ax.set_title(f"N = {n:,}", fontsize=13, weight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(THREADS)
        ax.set_xlabel("线程数" if zh else "Threads", labelpad=8)
        ax.set_ylim(-.09, max(1, max(data.values())) * 1.15)
        ax.grid(axis="y", color="#DFE6ED", linewidth=.8)
        ax.tick_params(length=0, colors="#384D62", pad=6)
        for edge, spine in ax.spines.items():
            spine.set_visible(edge == "bottom")
            spine.set_color("#BAC9D6")
        ax.axhline(1, linestyle="--", linewidth=1.3, color="#65798C")
        for k, (color, marker) in STYLES.items():
            ax.plot(x, [data[n, k, p] for p in THREADS], color=color, marker=marker,
                    lw=2.2, ms=7, markeredgecolor="white", label=f"K = {k}")
        peak, index = max((data[n, k, p], i) for k in STYLES for i, p in enumerate(THREADS))
        ax.annotate(f"{peak:.2f}×", (index, peak), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=11, weight="bold")
    axes[0].set_ylabel("加速比 (×)" if zh else "Speedup (×)", labelpad=9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.986, .966), ncol=3, frameon=False, columnspacing=1.3)
    with output.open("xb") as stream:
        fig.savefig(stream, dpi=160, format="png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("png", type=Path)
    args = parser.parse_args()
    if args.png.exists() or args.png.suffix.lower() != ".png":
        parser.error("Choose a new PNG file in an existing directory")
    try:
        plot(read_speedups(args.summary), args.png)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))
