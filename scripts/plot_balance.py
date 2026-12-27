"""Plot speedups over static row scheduling for one OpenMP team size."""

import argparse
import csv
import math
import os
from pathlib import Path

CASES = [(n, k) for n in (65536, 262144) for k in (16, 64)]
PATTERNS = ("uniform", "clustered", "shuffled")
STRATEGIES = ("static", "dynamic", "nnz")


def read_speedups(path, threads):
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["schedule"]
            if method == "serial" or int(row["threads"]) != threads:
                continue
            case = int(row["size"]), int(row["per_row"])
            key = row["pattern"], case, method
            if case not in CASES or key[0] not in PATTERNS or method not in STRATEGIES:
                raise ValueError(f"Unknown configuration {key}")
            value = float(row["speedup_vs_static"])
            if not math.isfinite(value) or value <= 0 or key in data:
                raise ValueError(f"Invalid or repeated measurement {key}")
            if method == "static" and not math.isclose(value, 1.0):
                raise ValueError(f"Invalid static baseline {key}")
            data[key] = value
    for pattern in PATTERNS:
        for case in CASES:
            for method in STRATEGIES:
                if (pattern, case, method) not in data:
                    raise ValueError(f"Missing {pattern} {case} {method} for {threads} threads")
    return data


def plot(data, output, threads):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "build/.mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    zh = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts), None)
    plt.rcParams.update({"font.family": zh or "DejaVu Sans", "font.size": 11,
                         "text.color": "#183149", "axes.labelcolor": "#384D62"})
    title = f"{threads} 线程下的 CSR 调度加速比" if zh else f"CSR scheduling speedup at {threads} threads"
    note = ("N 为方阵阶数，K 为每行平均非零元数。虚线表示相同线程数下的静态调度（1×）。"
            if zh else "N = matrix order, K = mean nonzeros per row. Dashed line = static scheduling at the same thread count (1×).")
    panels = ("行长均匀", "长行集中", "长行打散") if zh else ("Uniform rows", "Clustered long rows", "Shuffled rows")
    labels = ("动态调度", "按非零元数分区") if zh else ("Dynamic scheduling", "NNZ partitioning")
    fig, axes = plt.subplots(1, 3, figsize=(14, 6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.108, right=.98, bottom=.14, top=.74, wspace=.10)
    fig.text(.04, .902, title, fontsize=19, weight="bold")
    fig.text(.04, .836, note, fontsize=11, color="#50677A")
    for ax, pattern, name in zip(axes, PATTERNS, panels):
        ax.set_title(name, fontsize=13, weight="bold", pad=12)
        ax.set_yticks(range(len(CASES)))
        ax.set_yticklabels([f"N = {n:,}\nK = {k}" for n, k in CASES])
        ax.set_ylim(len(CASES) - .5, -.5)
        ax.set_xlim(0, max(data.values()) * 1.25)
        ax.set_xlabel("加速比 (×)" if zh else "Speedup (×)", labelpad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.8, color="#DFE6ED")
        ax.tick_params(length=0, pad=6, colors="#384D62")
        for edge, spine in ax.spines.items():
            spine.set_visible(edge == "left")
            spine.set_color("#BAC9D6")
        ax.axvline(1, lw=1.3, ls="--", color="#65798C", zorder=1)
        for method, offset, color, label in zip(STRATEGIES[1:], (-.18, .18), ("#0065B3", "#008372"), labels):
            values = [data[pattern, case, method] for case in CASES]
            bars = ax.barh([i + offset for i in range(len(CASES))], values, height=.30,
                           color=color, label=label, zorder=2)
            ax.bar_label(bars, fmt="%.2f×", padding=4, fontsize=10,
                         bbox={"facecolor": "white", "edgecolor": "none", "pad": .2})
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.98, .963), ncol=2, frameon=False)
    with output.open("xb") as stream:
        fig.savefig(stream, dpi=160, format="png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("png", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Choose a positive thread count")
    if args.png.exists() or args.png.suffix.lower() != ".png":
        parser.error("Choose a new PNG file in an existing directory")
    try:
        plot(read_speedups(args.summary, args.threads), args.png, args.threads)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        parser.error(str(exc))
