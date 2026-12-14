r"""
On the basis of the paper and author's sources, this is to plot the figures of quantitative morphology analysis.

Usage: each --group is a name followed by the <name>_mitochondria.csv files of its cells
  python plot_morphology.py --group Control a39_mitochondria.csv a39_2_mitochondria.csv ^
                            --group BSO a39_bso_mitochondria.csv a39_bso_1_mitochondria.csv --out morphology
Outputs (PNG): <out>_fig2_<group>.png for every group, <out>_fig4.png;
               tables: <out>_cell_means.csv, <out>_stats.csv

Plus: also includes plotting a figure for the IMS width to satisfy new requirements.

"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import mannwhitneyu

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0})
BAR_COLOR = "#002147"                                    # Fig. 2 bars (navy)
GROUP_COLORS = ["#75706F", "#3FBBE8", "#E23C37", "#5AB45A", "#9B5DE5", "#F2A541"]   # Fig. 4 dots
HEAT_CMAP = LinearSegmentedColormap.from_list("white_orange_red", ["white", "orange", "red"])
# Fig. 2: (panel, column, x label, factor, bin width, leave out values above this quantile)
FIG2 = [("B", "cristae_perc_inner", "Percentage of cristae volume (%)", 100, 2, None),
        ("C", "intercristae_dist_nm", "Average planar inter-cristae distance (nm)", 1, 2, 0.99),
        ("D", "length_um", "Length (\u00b5m)", 1, 0.5, None),
        ("E", "diameter_nm", "Average diameter (nm)", 1, 10, 0.999),
        ("F", "sphericity", "Sphericity", 1, 0.02, None)]
IMS_PANEL = ("H", "ims_width_nm", "Average intermembrane space width (nm)", 1, 2, 0.99)   # as panel C
# Fig. 4: (panel, column, y label)
FIG4 = [("C", "cristae_perc_inner", "Fraction of cristae volume"),
        ("D", "intercristae_dist_nm", "Average planar inter-cristae\ndistance (nm)"),
        ("E", "length_um", "Length (\u00b5m)"),
        ("F", "sphericity", "Sphericity"),
        ("G", "diameter_nm", "Average diameter (nm)"),
        ("H","ims_width_nm","Average IMS width (nm)")] # new
BRANCH_BINS = [(0, 0, "0"), (1, 2, "1-2"), (3, 4, "3-4"), (5, np.inf, ">4")]      # Fig. 2G rows
END_BINS = [(2, 2, "2"), (3, 4, "3-4"), (5, 6, "5-6"), (7, np.inf, ">6")]         # Fig. 2G columns


def remove_outliers(data):
    by_group = data.groupby("group", sort=False)
    keep = pd.Series(True, index=data.index)
    for col in ("length_um", "diameter_nm"):
        low = by_group[col].transform(lambda v: v.quantile(0.01))
        high = by_group[col].transform(lambda v: v.quantile(0.99))
        keep &= data[col].between(low, high)
    return data[keep]


def stars(p):
    return "****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


def histogram(ax, values, label, width, upper_quantile, capped):
    n = len(values)
    if upper_quantile is not None:
        values = values[values < np.quantile(values, upper_quantile)]
    if capped:                                     # length: pool everything above the 99th percentile
        threshold = round(np.quantile(values, 0.99))
        values = np.where(values > threshold, threshold + 0.75, values)
        edges = np.arange(0, threshold + 1.0 + 1e-9, width)
        ticks = list(range(0, threshold - 2, 2))
        ax.set_xticks(ticks + [threshold + 0.75], [str(t) for t in ticks] + [f">{threshold}"])
    else:
        edges = np.arange(np.floor(values.min() / width) * width, values.max() + width, width)
    ax.hist(values, bins=edges, color=BAR_COLOR, edgecolor="white", linewidth=0.5)
    ax.set_xlabel(f"{label}\n(n = {n:,})")
    ax.set_ylabel("Number of mitochondria")


def heatmap(ax, d):
    ends = d.n_end_points.clip(lower=2)                  # fewer than 2 end points counted as 2 (authors)
    keep = ~((d.n_branching_points == 0) & (ends > 2))   # removed in FigurePaperHeLa.R
    b, e = d.n_branching_points[keep], ends[keep]
    table = np.array([[((b >= b0) & (b <= b1) & (e >= e0) & (e <= e1)).sum() for e0, e1, _ in END_BINS]
                      for b0, b1, _ in BRANCH_BINS])
    image = ax.imshow(np.ma.masked_equal(table, 0), cmap=HEAT_CMAP, origin="lower", vmin=0)
    for i in range(len(BRANCH_BINS)):
        for j in range(len(END_BINS)):
            if table[i, j]:
                ax.text(j, i, f"{100 * table[i, j] / table.sum():.1f}%", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(END_BINS)), [x[2] for x in END_BINS])
    ax.set_yticks(range(len(BRANCH_BINS)), [x[2] for x in BRANCH_BINS])
    ax.set_xlabel("End points")
    ax.set_ylabel("Branching points")
    plt.colorbar(image, ax=ax, label="Frequency", shrink=0.8)


def fig2(data, names, out):
    for name in names:
        d = data[data.group == name]
        fig, axes = plt.subplots(4, 2, figsize=(10, 14.6))
        for ax, (panel, col, label, factor, width, upper) in zip(axes.flat, FIG2):
            histogram(ax, d[col].dropna().to_numpy() * factor, label, width, upper, capped=(panel == "D"))
        heatmap(axes.flat[5], d)
        _, col, label, factor, width, upper = IMS_PANEL
        histogram(axes.flat[6], d[col].dropna().to_numpy() * factor, label, width, upper, capped=False)
        axes.flat[7].axis("off")
        for ax, panel in zip(axes.flat, "BCDEFGH"):
            ax.text(-0.18, 1.04, panel, transform=ax.transAxes, fontsize=16, fontweight="bold")
        fig.suptitle(name, fontsize=13)
        fig.tight_layout()
        fig.savefig(f"{out}_fig2_{name}.png", dpi=300)
        plt.close(fig)


def fig4(data, pairs, names, out, unit):
    data = remove_outliers(data)
    if unit == "cell":
        dots = data.groupby(["group", "cell"], sort=False)[[c for _, c, _ in FIG4]].mean().reset_index()
        per_cell_pairs = pairs.groupby(["group", "cell"], sort=False).dist_nm.mean()
        dots["intercristae_dist_nm"] = [per_cell_pairs[(g, c)] for g, c in zip(dots.group, dots.cell)]
        dots.to_csv(f"{out}_cell_means.csv", index=False)
        size, jitter, tag, count = 14, 0.08, "", "N"
    else:
        dots, size, jitter, tag, count = data, 5, 0.15, "_per_mito", "n"
    rng = np.random.default_rng(0)
    stats = []
    fig, axes = plt.subplots(1, len(FIG4), figsize=(2.6 * len(FIG4), 3.6))
    for ax, (panel, col, label) in zip(axes, FIG4):
        values = [dots.loc[dots.group == n, col].dropna().to_numpy() for n in names]
        for i, (v, color) in enumerate(zip(values, GROUP_COLORS)):
            ax.scatter(i + rng.uniform(-jitter, jitter, len(v)), v, s=size, color=color, zorder=2)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="D", color="black",
                        ms=7, capsize=10, lw=1.2, zorder=3)
        if len(names) == 2:
            p = mannwhitneyu(values[0], values[1]).pvalue
            stats.append({"panel": panel, "variable": col, "unit": unit, "n1": len(values[0]), "n2": len(values[1]),
                          "mean1": values[0].mean(), "sd1": values[0].std(ddof=1),
                          "mean2": values[1].mean(), "sd2": values[1].std(ddof=1), "p": p})
            top, low = max(v.max() for v in values), min(v.min() for v in values)
            y = top + 0.08 * (top - low)
            ax.plot([0, 0, 1, 1], [y, y + 0.03 * (top - low), y + 0.03 * (top - low), y], color="black", lw=1)
            ax.text(0.5, y + 0.05 * (top - low), stars(p), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(names)), [f"{n}\n({count} = {len(v)})" for n, v in zip(names, values)])
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_ylabel(label)
        ax.text(-0.35, 1.04, panel, transform=ax.transAxes, fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{out}_fig4{tag}.png", dpi=300)
    pd.DataFrame(stats).to_csv(f"{out}_stats{tag}.csv", index=False)
    return pd.DataFrame(stats)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", nargs="+", action="append", required=True, help="NAME CELL1.csv [CELL2.csv ...]")
    p.add_argument("--unit", choices=["cell", "mito"], default="cell",
                   help="Fig. 4 data points: cell means (paper) or single mitochondria")
    p.add_argument("--out", required=True, help="output path without extension")
    args = p.parse_args()

    names = [name for name, *_ in args.group]
    data = pd.concat([pd.read_csv(f).assign(group=name, cell=os.path.basename(f))
                      for name, *files in args.group for f in files], ignore_index=True)
    pairs = pd.concat([pd.read_csv(f.replace("_mitochondria.csv", "_intercristae_pairs.csv"))
                       .assign(group=name, cell=os.path.basename(f))
                       for name, *files in args.group for f in files], ignore_index=True)
    fig2(data, names, args.out)
    stats = fig4(data, pairs, names, args.out, args.unit)
    print(data.groupby("group", sort=False).agg(cells=("cell", "nunique"), mitochondria=("mito_id", "size")))
    if len(stats):
        print(stats.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
