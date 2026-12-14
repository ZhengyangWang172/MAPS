#!/usr/bin/env python3
"""
Fig. 3D-F based on bioRxiv 10.1101/2025.07.28.667278, drawn in the paper's style from
maps_protein_localization.py site tables.

Example
  python plot_fig3.py --group Control results/no_bso_q0.998_sites.csv \
                      --group BSO results/bso_q0.998_sites.csv --out results/fig3
"""
import argparse
from itertools import combinations

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, gaussian_kde, mannwhitneyu

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
                     "pdf.fonttype": 42})
GROUP_COLORS = ["#E23C37", "#4682BE", "#5AB45A", "#9B5DE5", "#F2A541", "#8C8C8C"]
VOLUMES = [(1, "Volume III\n(Intermembrane\nspace)", "#56A696"),   # bottom of the stack
           (3, "Volume II\n(Matrix)", "#EEC473"),
           (2, "Volume I\n(Cristae)", "#E23132")]                    # top of the stack


def stars(p):
    return "****" if p < 1e-4 else "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "ns"


def bw_nrd0(x):
    # R's default bandwidth (Silverman's rule), returned as a factor for scipy's gaussian_kde
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    lo = min(sd, iqr / 1.34) or sd or abs(x[0]) or 1.0
    return 0.9 * lo * len(x) ** -0.2 / sd if sd > 0 else 1.0


def holm(ps):
    ps = np.asarray(ps, float)
    adj, running = np.empty_like(ps), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(running, 1.0)
    return adj


def load(groups, snapped, exclude_border):
    frames = [pd.read_csv(f).assign(condition=g[0], source=f) for g in groups for f in g[1:]]
    df = pd.concat(frames, ignore_index=True)
    df = df[df.mito_id > 0]
    if exclude_border:
        df = df[~df.mito_touches_z_border]
    df["comp_label"] = df["label_snapped" if snapped else "labels"]
    return df


# ---------------------------------------------------------------- panels
def panel_d(ax, counts, names):
    frac = counts.div(counts.sum(axis=1), axis=0) * 100
    x = np.arange(len(names))
    bottom = np.zeros(len(names))
    for lab, legend, color in VOLUMES:
        ax.bar(x, frac[lab].to_numpy(), 0.62, bottom=bottom, color=color, label=legend, edgecolor="none")
        bottom += frac[lab].to_numpy()
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Percentage (%)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9,
              handlelength=1.4, labelspacing=0.9)
    ax.set_xlim(-0.6, len(names) - 0.4)


def panel_e(ax, data, names, colors, tests, ylim=None):
    pos = [i for i, d in enumerate(data) if len(d) > 1]
    parts = ax.violinplot([data[i] for i in pos], positions=pos, widths=0.75, showextrema=False,
                          bw_method=lambda k: bw_nrd0(k.dataset[0]))
    for body, i in zip(parts["bodies"], pos):
        body.set(facecolor=colors[i], edgecolor="black", linewidth=1.6, alpha=1)
    for i in pos:
        m, s = np.mean(data[i]), np.std(data[i], ddof=1)
        ax.errorbar(i, m, yerr=s, fmt="o", color="black", ms=4.5, capsize=7, capthick=1.4, elinewidth=1.4, zorder=3)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Distance from inner boundary\nmembrane (nm)")
    pooled = np.concatenate([d for d in data if len(d)]) if any(len(d) for d in data) else np.array([0.0])
    lo, hi = (ylim if ylim else (pooled.min(), pooled.max()))
    span = (hi - lo) or 1.0
    pairs = sorted(tests, key=lambda t: (t["j"] - t["i"], t["i"]))
    for k, t in enumerate(pairs):
        y = hi + (0.07 + 0.11 * k) * span
        ax.plot([t["i"], t["i"], t["j"], t["j"]], [y - 0.025 * span, y, y, y - 0.025 * span], color="black", lw=1.1)
        ax.text((t["i"] + t["j"]) / 2, y + 0.005 * span, t["stars"], ha="center", va="bottom", fontsize=11)
    ax.set_ylim(lo - 0.05 * span, hi + (0.12 + 0.11 * max(len(pairs), 1)) * span)
    ax.set_xlim(-0.6, len(names) - 0.4)


def panel_f(ax, data, names, colors, xmax=None):
    valid = [d for d in data if len(d) > 1]
    if not valid:
        return
    pooled = np.concatenate(valid)
    lo, hi = pooled.min(), (xmax if xmax else pooled.max())
    grid = np.linspace(lo, hi, 512)
    for d, n, c in zip(data, names, colors):
        if len(d) > 1:
            ax.plot(grid, gaussian_kde(d, bw_method=bw_nrd0(d))(grid), color=c, lw=1.8, label=n)
    ax.set_xlim(left=0 if lo >= 0 else lo, right=hi)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Distance from cristae junctions (nm)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, loc="upper right", fontsize=10)


# ---------------------------------------------------------------- statistics
def run_tests(data, names, panel, use_holm):
    rows = []
    for i, j in combinations(range(len(names)), 2):
        if len(data[i]) < 2 or len(data[j]) < 2:
            continue
        u, p = mannwhitneyu(data[i], data[j], alternative="two-sided")
        rows.append({"panel": panel, "comparison": f"{names[i]} vs {names[j]}", "test": "Mann-Whitney U (two-sided)",
                     "statistic": u, "p": p, "i": i, "j": j,
                     "rank_biserial_r": 2 * u / (len(data[i]) * len(data[j])) - 1,
                     "n1": len(data[i]), "n2": len(data[j]),
                     "mean1_nm": np.mean(data[i]), "sd1_nm": np.std(data[i], ddof=1), "median1_nm": np.median(data[i]),
                     "mean2_nm": np.mean(data[j]), "sd2_nm": np.std(data[j], ddof=1), "median2_nm": np.median(data[j])})
    if rows:
        for r, ph in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = ph
            r["stars"] = stars(ph if use_holm else r["p"])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", nargs="+", action="append", required=True, metavar=("NAME", "SITES_CSV"),
                   help="group name followed by one or more *_sites.csv files; repeat per group")
    p.add_argument("--out", required=True, help="output prefix, e.g. results/fig3")
    p.add_argument("--snapped", action="store_true", help="panel D: assign background sites to the nearest label")
    p.add_argument("--exclude-z-border", action="store_true", help="drop mitochondria touching the z border")
    p.add_argument("--holm", action="store_true", help="stars from Holm-adjusted P (paper: raw P)")
    p.add_argument("--pairwise", action="store_true", help="kept for compatibility; all pairs are always tested")
    p.add_argument("--e-ylim", type=float, nargs=2, default=None, metavar=("MIN", "MAX"), help="panel E y range (nm)")
    p.add_argument("--f-xmax", type=float, default=None, help="panel F upper x limit (nm), e.g. 130 as in the paper")
    args = p.parse_args()

    names = [g[0] for g in args.group]
    colors = (GROUP_COLORS * 3)[:len(names)]
    df = load(args.group, args.snapped, args.exclude_z_border)

    # D: counts in volumes I-III only
    d3 = df[df.comp_label.isin([1, 2, 3])]
    counts = d3.groupby(["condition", "comp_label"]).size().unstack(fill_value=0) \
               .reindex(index=names, columns=[1, 2, 3], fill_value=0)
    n_mitos = [df[(df.condition == n) & df.comp_label.isin([1, 2, 3])].groupby(["source", "mito_id"]).ngroups
               for n in names]
    stats = []
    if len(names) > 1 and (counts.sum(axis=0) > 0).sum() > 1:
        tab = counts.loc[:, counts.sum(axis=0) > 0]
        chi2, pc, dof, _ = chi2_contingency(tab)
        stats.append({"panel": "3D", "comparison": " vs ".join(names), "test": "chi-square (not shown in the paper)",
                      "statistic": chi2, "p": pc, "dof": dof,
                      "cramers_v": np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))})
    e_data = [df.loc[df.condition == n, "dist_ibm_nm"].dropna().to_numpy() for n in names]
    f_data = [df.loc[df.condition == n, "dist_cj_nm"].dropna().to_numpy() for n in names]
    e_tests = run_tests(e_data, names, "3E", args.holm)
    f_tests = run_tests(f_data, names, "3F", args.holm)
    stats += e_tests + f_tests

    # combined figure (D, E, F stacked as in the paper's right column) + single panels
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 11.5), gridspec_kw={"height_ratios": [1, 1.1, 1]})
    panel_d(axes[0], counts, names)
    panel_e(axes[1], e_data, names, colors, e_tests, args.e_ylim)
    panel_f(axes[2], f_data, names, colors, args.f_xmax)
    for ax, letter in zip(axes, "DEF"):
        ax.text(-0.2, 1.04, letter, transform=ax.transAxes, fontsize=16, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    for letter, draw, size in [("D", lambda a: panel_d(a, counts, names), (4.8, 3.6)),
                               ("E", lambda a: panel_e(a, e_data, names, colors, e_tests, args.e_ylim), (4.6, 3.8)),
                               ("F", lambda a: panel_f(a, f_data, names, colors, args.f_xmax), (4.6, 3.4))]:
        fig, ax = plt.subplots(figsize=size)
        draw(ax)
        fig.tight_layout()
        fig.savefig(f"{args.out}_{letter}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{args.out}_{letter}.pdf", bbox_inches="tight")
        plt.close(fig)

    frac = counts.div(counts.sum(axis=1), axis=0) * 100
    table = pd.concat([counts.rename(columns={1: "n_IMS", 2: "n_Cristae", 3: "n_Matrix"}),
                       frac.rename(columns={1: "pct_IMS", 2: "pct_Cristae", 3: "pct_Matrix"})], axis=1)
    table["n_mitochondria"] = n_mitos
    table.to_csv(f"{args.out}_3D_counts.csv")
    stats = pd.DataFrame(stats).drop(columns=["i", "j"], errors="ignore")
    stats.to_csv(f"{args.out}_stats.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(table.round(1).to_string(), "\n")
        print(stats.to_string(index=False) if len(stats) else "single group: no tests")
    for n, c, m in zip(names, counts.sum(axis=1), n_mitos):
        print(f"D legend: {n}: {c:,} labels from {m} mitochondria")


if __name__ == "__main__":
    main()
