"""Plot the V2.0 uniform-input speedups and the empirical eight-thread Roofline."""

import argparse
import csv
import math
import os
from pathlib import Path

SIZES = (4096, 65536, 262144, 1048576)
WIDTHS = (4, 16, 64)
METHODS = ("static", "avx2_32", "avx2_16")
NAVY, BLUE, TEAL, RUST = "#183149", "#1764AA", "#008372", "#B74D10"


def positive(row, key):
    value = float(row[key])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected a finite positive {key}")
    return value


def read_results(folder):
    ceilings, speeds, points = {}, {}, {}
    with (folder / "ceilings.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["mode"]
            if int(row["threads"]) != 8 or name not in ("triad", "compute") or name in ceilings:
                raise ValueError(f"Invalid or repeated eight-thread ceiling {name}")
            ceilings[name] = positive(row, "median_rate")
    if len(ceilings) != 2:
        raise ValueError("Expected triad and compute ceilings")

    expected = {(n, k, m) for n in SIZES for k in WIDTHS for m in METHODS
                if n <= 65536 or m != "avx2_16"}
    with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["pattern"] != "uniform" or row["method"] not in METHODS:
                continue
            n, k, method = int(row["size"]), int(row["per_row"]), row["method"]
            key = n, k, method
            if int(row["threads"]) != 8 or key not in expected or key in speeds:
                raise ValueError(f"Unexpected or repeated eight-thread result {key}")
            speeds[key] = positive(row, "speedup_vs_serial")
            if n in SIZES[-2:] and method == "avx2_32":
                points[n, k] = positive(row, "intensity"), positive(row, "gflops")
    if expected - speeds.keys():
        raise ValueError(f"Missing configuration {min(expected - speeds.keys())}")
    return speeds, points, ceilings


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D6E1E9", lw=.9)
    ax.tick_params(which="both", length=0, pad=6, colors="#384D62")
    for edge, spine in ax.spines.items():
        spine.set_visible(edge in ("left", "bottom"))
        spine.set_color("#B5C6D3")


def save(fig, path, plt):
    with path.open("xb") as stream:
        fig.savefig(stream, dpi=210, format="png", facecolor="white")
    plt.close(fig)


def plot_speedup(plt, speeds, path, zh):
    labels = (("静态标量", "AVX2 32 位", "AVX2 16 位") if zh else
              ("Static scalar", "AVX2 32-bit", "AVX2 16-bit"))
    fig, axes = plt.subplots(1, 4, figsize=(11.6, 5.65), sharey=True)
    fig.subplots_adjust(left=.087, right=.983, top=.742, bottom=.226, wspace=.09)
    fig.text(.031, .913, "8 线程 CSR 加速比" if zh else "8-thread CSR speedup",
             fontsize=19, weight="bold")
    for panel, (n, ax) in enumerate(zip(SIZES, axes)):
        style(ax)
        if panel:
            ax.spines["left"].set_visible(False)
        ax.set_title(f"N = {n:,}", fontsize=14, weight="bold", pad=11)
        ax.set_xticks(range(3), [str(k) for k in WIDTHS])
        ax.set_xlim(-.53, 2.53)
        ax.axhline(1, ls="--", color="#354A60", lw=1.3, zorder=3)
        methods = METHODS if n <= 65536 else METHODS[:2]
        width = .8 / len(methods)
        for j, method in enumerate(methods):
            xs = [i + (j - (len(methods)-1)/2) * width for i in range(3)]
            ys = [speeds[n, k, method] for k in WIDTHS]
            ax.bar(xs, ys, width=.91*width, color=("#859BB0", BLUE, TEAL)[j],
                   label=labels[j], zorder=2)
    axes[0].set_ylim(0, max(1, max(speeds.values())) * 1.10)
    axes[0].set_ylabel("相对串行加速比（倍）" if zh else "Speedup over serial (×)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center right",
               bbox_to_anchor=(.989, .932), ncol=3, frameon=False,
               handlelength=1.3, handletextpad=.5, columnspacing=1.1)
    fig.text(.535, .096, "每行非零元数 K" if zh else "Nonzeros per row K", ha="center")
    note = ("虚线为串行基准（1 倍）。N 为方阵阶数，超过 65,536 列时不采用 16 位列号。"
            if zh else "Dashed line = serial (1×). 16-bit indices apply only up to 65,536 columns.")
    fig.text(.031, .025, note, color="#50677A", fontsize=13)
    save(fig, path, plt)


def plot_roofline(plt, points, ceilings, path, zh):
    from matplotlib import ticker

    bandwidth, peak = ceilings["triad"], ceilings["compute"]
    ridge = peak / bandwidth
    xs, ys = zip(*points.values())
    pad = (max(xs) - min(xs)) * .16
    if pad <= 0:
        raise ValueError("Expected distinct operational intensities")
    x0, x1 = min(xs) - pad, max(xs) + pad
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.65))
    fig.subplots_adjust(left=.099, right=.979, top=.744, bottom=.235, wspace=.20)
    title = "8 线程 AVX2 与实测屋顶" if zh else "8-thread AVX2 Roofline"
    fig.text(.031, .913, title, fontsize=19, weight="bold")
    whole, detail = axes
    whole.set_title("全图（双对数）" if zh else "Log-log overview", pad=11, weight="bold")
    whole.set_ylabel("吞吐量 (GFLOP/s)" if zh else "Throughput (GFLOP/s)")
    whole.set_xscale("log")
    whole.set_yscale("log")
    whole.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    whole.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    left = min(x0, ridge) / 2
    whole.set_xlim(left, max(x1, ridge) * 4)
    whole.set_ylim(min(min(ys), left * bandwidth) * .70, max(peak, max(ys)) * 1.55)
    whole.axvspan(x0, x1, color="#E1F2F0", zorder=0)
    whole.text(.037, .952, f"B = {bandwidth:.1f} GB/s\nP = {peak:.1f} GFLOP/s",
               transform=whole.transAxes, va="top", color=NAVY, fontsize=12,
               bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": .90})
    detail.set_title("局部放大（线性）" if zh else "Linear detail", pad=11, weight="bold")
    detail.set_xlim(x0, x1)
    detail.set_ylim(0, max(max(ys), min(peak, bandwidth*x1)) * 1.25)
    detail.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    for k in WIDTHS:
        center = sum(points[n, k][0] for n in SIZES[-2:]) / 2
        detail.axvline(center, ymax=.85, color="#CBD9E2", ls=":", lw=1.1, zorder=1)
        detail.text(center, .96, f"K={k}", transform=detail.get_xaxis_transform(),
                    ha="center", va="top", color="#50677A", fontsize=12)
    for ax in axes:
        style(ax)
        lo, hi = ax.get_xlim()
        coords = [lo, ridge, hi] if lo < ridge < hi else [lo, hi]
        ax.plot(coords, [min(peak, x*bandwidth) for x in coords], lw=2.5, color=TEAL,
                label="实测参考线" if zh else "Empirical roof", zorder=2)
        # A hollow circle and a smaller filled diamond stay distinct even if coincident.
        for n, marker, face, edge, size in ((SIZES[-2], "o", "none", BLUE, 12),
                                            (SIZES[-1], "D", RUST, "white", 8)):
            xx, yy = zip(*(points[n, k] for k in WIDTHS))
            ax.plot(xx, yy, ls="none", marker=marker, ms=size, mfc=face, mec=edge,
                    mew=2.3 if marker == "o" else .8, label=f"N = {n:,}", zorder=4)
    fig.legend(*detail.get_legend_handles_labels(), loc="center right",
               bbox_to_anchor=(.993, .93), ncol=3, frameon=False, fontsize=12.5,
               handlelength=1.25, handletextpad=.35, columnspacing=.87)
    fig.text(.535, .107, "模型运算强度 (FLOP/B)" if zh else "Model intensity (FLOP/B)", ha="center")
    note = ("列号为 32 位，模型按 x 读取一次估算。缓存复用可能使实测点高于带宽参考线。"
            if zh else "32-bit indices, x read once in the model. Cache reuse can lift points above the bandwidth line.")
    fig.text(.031, .028, note, color="#50677A", fontsize=12.5)
    save(fig, path, plt)


def plot(folder):
    out = folder / "speedup.png", folder / "roofline.png"
    if any(path.exists() for path in out):
        raise ValueError("Refusing to overwrite speedup.png or roofline.png")
    speeds, points, ceilings = read_results(folder)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "build/.mplconfig"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    zh = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts), None)
    plt.rcParams.update({"font.family": zh or "DejaVu Sans", "font.size": 14,
                         "text.color": NAVY, "axes.labelcolor": "#384D62"})
    plot_speedup(plt, speeds, out[0], zh)
    plot_roofline(plt, points, ceilings, out[1], zh)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    try:
        plot(args.folder)
    except (OSError, ValueError, TypeError, KeyError, ImportError, csv.Error) as exc:
        parser.error(str(exc))
