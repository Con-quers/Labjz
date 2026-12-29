"""Compare AVX2 and 16-bit CSR indices against each team's scalar baseline."""

import argparse
import csv
import math
import os
from pathlib import Path

SIZES = (4096, 65536, 262144)
WIDTHS = (4, 16, 64)
TEAMS = (1, 8)
VARIANTS = ("scalar32", "avx2_32", "scalar16", "avx2_16")


def read_speedups(path):
    expected = {(p, n, k, v) for p in TEAMS for n in SIZES for k in WIDTHS
                for v in VARIANTS if n <= 65536 or v.endswith("32")}
    data = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            variant = row["variant"]
            if variant == "serial":
                continue
            key = int(row["threads"]), int(row["size"]), int(row["per_row"]), variant
            if key not in expected or row.get("pattern", "uniform") != "uniform":
                raise ValueError(f"Unexpected configuration {key}")
            value = float(row["speedup_vs_scalar32"])
            if not math.isfinite(value) or value <= 0 or key in data:
                raise ValueError(f"Invalid or repeated speedup {key}")
            if variant == "scalar32" and not math.isclose(value, 1.0):
                raise ValueError(f"Invalid scalar baseline {key}")
            data[key] = value
    missing = expected - data.keys()
    if missing:
        raise ValueError(f"Missing configuration {min(missing)}")
    return data


def plot(data, output):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "build/.mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, ticker

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts), None)
    plt.rcParams.update({"font.family": font or "DejaVu Sans", "font.size": 11,
                         "text.color": "#183149", "axes.labelcolor": "#384D62"})
    if font:
        title = "CSR 乘法的向量化与列索引压缩"
        note = "虚线为相同线程数下的静态调度标量核（32 位列索引，1×）。N 为方阵阶数，K 为每行非零元数。"
        labels = ("AVX2 · 32 位索引", "标量 · 16 位索引", "AVX2 · 16 位索引")
        foot = ("K = 4 时，AVX2 路径仅执行标量尾循环。N = 262,144 时，列号超出 16 位无符号整数范围，压缩索引不适用。")
    else:
        title = "CSR vectorization and column index compression"
        note = "Dashed line = static scalar kernel with 32-bit indices at the same thread count (1×). N = order, K = nonzeros per row."
        labels = ("AVX2 · 32-bit indices", "Scalar · 16-bit indices", "AVX2 · 16-bit indices")
        foot = "At K = 4 the AVX2 path runs only the scalar tail. At N = 262,144 the column range exceeds 16 bits, so compression is unavailable."

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 10), sharex=True, sharey=True)
    fig.subplots_adjust(left=.184, right=.98, top=.768, bottom=.14, wspace=.085)
    fig.text(.035, .942, title, fontsize=19, weight="bold")
    fig.text(.035, .900, note, color="#50677A")
    fig.text(.035, .034, foot, color="#50677A", fontsize=10.5)
    # The final group needs only one bar per row. Keep the two panels aligned.
    centers = (0, 1, 2, 3.2, 4.2, 5.2, 6.2, 6.8, 7.4)
    cases = [(n, k) for n in SIZES for k in WIDTHS]
    for ax, p in zip(axes, TEAMS):
        ax.set_title(f"{p} 线程" if font else f"{p} thread" + ("s" if p > 1 else ""),
                     fontsize=14, weight="bold", pad=11)
        ax.set_yticks(centers)
        ax.set_yticklabels([f"K = {k}" for _, k in cases])
        ax.set_ylim(7.76, -.51)
        ax.set_xlim(0, max(data.values()) * 1.21)
        ax.set_xlabel("加速比 (×)" if font else "Speedup (×)", labelpad=6)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6))
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=.8, color="#DFE6ED")
        ax.tick_params(length=0, pad=7, colors="#384D62")
        for edge, spine in ax.spines.items():
            spine.set_visible(edge == "left")
            spine.set_color("#BAC9D6")
        ax.axvline(1, lw=1.35, ls="--", color="#52687B", zorder=1)
        for y in (2.6, 5.78):
            ax.axhline(y, xmin=-.38 if ax is axes[0] else 0, lw=1, color="#CFDCE6", clip_on=False)
        for j, (variant, label, color) in enumerate(zip(VARIANTS[1:], labels, ("#1764AA", "#CB681C", "#008372"))):
            ys, values = [], []
            for y, (n, k) in zip(centers, cases):
                if (p, n, k, variant) in data:
                    ys.append(y + (j - 1) * .27 if n <= 65536 else y)
                    values.append(data[p, n, k, variant])
            bars = ax.barh(ys, values, height=.215, color=color, label=label, zorder=2)
            ax.bar_label(bars, fmt="%.2f×", padding=4, fontsize=10,
                         bbox={"facecolor": "white", "edgecolor": "none", "pad": .1})
    for n, y in zip(SIZES, centers[1::3]):
        axes[0].text(-.39, y, f"N = {n:,}", transform=axes[0].get_yaxis_transform(),
                     va="center", weight="bold", fontsize=11.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center left",
               bbox_to_anchor=(.029, .855), ncol=3, frameon=False)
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
    except (OSError, ValueError, TypeError, KeyError, ImportError, csv.Error) as exc:
        parser.error(str(exc))
