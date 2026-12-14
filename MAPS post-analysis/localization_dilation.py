"""
Fig. 3D with the matrix split in two (the same stacked bars as panel D of plot_fig3.py, four regions).

  Volume I     cristae
  Volume II-1  matrix near cristae: matrix voxels covered when the cristae are dilated by --thickness
               voxels, with a ball of that radius as in MAPS' add_IB_coating (thickness 1 = the 6 face
               neighbours; the radius counts voxels, so the layer is thicker in z than in x-y)
  Volume II-2  remaining matrix
  Volume III   intermembrane space

Usage: cd /d "D:\Zhengyang\For MAPS\20260723_Shuwen\2026-10-27\localization"
set M=D:\Zhengyang\For MAPS\20260723_Shuwen\2026-10-27\input\output_0.75\Postprocessed
python "D:\Zhengyang\For MAPS\localization_dilation.py"
--group Control a39_q0.998_sites.csv "%M%\3HA-A39.ims - 3HA-A39.tif" a39_2_q0.998_sites.csv "%M%\3HA-A39_2.ims - 3HA-A39_2.tif" a39_3_q0.998_sites.csv "%M%\3HA-A39_3.ims - 3HA-A39_3.tif" a39_4_q0.998_sites.csv "%M%\3HA-A39_4.ims - 3HA-A39_4.tif" --group BSO a39_bso_q0.998_sites.csv "%M%\3HA-A39 BSO.ims - 3HA-A39 BSO.tif" a39_bso_1_q0.998_sites.csv "%M%\3HA-A39 BSO_1.ims - 3HA-A39 BSO_1.tif" --out fig3D_dilation_a39
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from skimage.morphology import ball

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
                     "pdf.fonttype": 42})
NEAR_CRISTAE = 5                  # MAPS uses 0-4
# (region code, legend, colour), from the bottom of the stack to the top; colours of plot_fig3.py + one new
REGIONS = [(1, "Volume III\n(Intermembrane\nspace)", "#56A696"),
           (3, "Volume II-2\n(Matrix)", "#EEC473"),
           (NEAR_CRISTAE, "Volume II-1\n(Matrix within\n{t} voxel(s)\nof cristae)", "#F08A3C"),
           (2, "Volume I\n(Cristae)", "#E23132")]


def site_regions(sites_csv, mask_tif, thickness):
    mask = tifffile.imread(mask_tif)
    near = ndimage.binary_dilation(mask == 2, structure=ball(thickness)) & (mask == 3)   # matrix near cristae
    sites = pd.read_csv(sites_csv)
    sites = sites[(sites.mito_id > 0) & sites.labels.isin([1, 2, 3])]
    z, y, x = (np.rint(sites[c]).astype(int).to_numpy() for c in ("z", "y", "x"))
    labels = sites.labels.to_numpy()
    if (mask[z, y, x] != labels).any():                           # check if the input pair are corresponding
        raise SystemExit(f"{mask_tif} is not the mask that {sites_csv} was computed on")
    return pd.DataFrame({"region": np.where(near[z, y, x], NEAR_CRISTAE, labels),
                         "mito": sites_csv + ":" + sites.mito_id.astype(str).to_numpy()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", nargs="+", action="append", required=True,
                   help="NAME SITES1 MASK1 [SITES2 MASK2 ...]")
    p.add_argument("--thickness", type=int, default=1,
                   help="thickness of the near-cristae matrix layer in voxels (default 1)")
    p.add_argument("--out", required=True, help="output path without extension; _t<thickness> is added")
    args = p.parse_args()
    out = f"{args.out}_t{args.thickness}"

    names, counts, n_mitos = [], [], []
    for name, *files in args.group:
        if len(files) % 2:
            raise SystemExit(f"group {name}: give the files as pairs of sites table and mask")
        d = pd.concat([site_regions(s, m, args.thickness) for s, m in zip(files[::2], files[1::2])],
                      ignore_index=True)
        names.append(name)
        counts.append(d.region.value_counts().reindex([r for r, _, _ in REGIONS], fill_value=0))
        n_mitos.append(d.mito.nunique())
    counts = pd.DataFrame(counts, index=names).rename_axis(columns=None)
    frac = counts.div(counts.sum(axis=1), axis=0) * 100

    # 100 % stacked bars, as Fig. 3D
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    x, bottom = np.arange(len(names)), np.zeros(len(names))
    for code, legend, color in REGIONS:
        ax.bar(x, frac[code].to_numpy(), 0.62, bottom=bottom, color=color, edgecolor="none",
               label=legend.format(t=args.thickness))
        bottom += frac[code].to_numpy()
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Percentage (%)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9,
              handlelength=1.4, labelspacing=0.9)
    fig.tight_layout()

    fig.savefig(f"{out}.png", dpi=300, bbox_inches="tight")

    short = {1: "IMS", 2: "Cristae", 3: "Matrix2", NEAR_CRISTAE: "Matrix1_near_cristae"}
    table = pd.concat([counts.rename(columns=lambda c: "n_" + short[c]),
                       frac.rename(columns=lambda c: "pct_" + short[c])], axis=1)
    table["n_mitochondria"] = n_mitos
    table["thickness_vox"] = args.thickness
    table.to_csv(f"{out}_counts.csv")
    print(table.round(1).to_string())


if __name__ == "__main__":
    main()
