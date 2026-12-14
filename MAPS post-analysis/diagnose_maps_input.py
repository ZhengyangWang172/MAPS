#!/usr/bin/env python3
"""

For every .tif in the given folder, it prints
  - shape, axes, dtype and the ImageJ voxel size
  - per channel: min, 0.75 % quantile, median, 99 % quantile, max, and the share of voxels at the minimum
    (a large share = zero padding, which breaks MAPS' min-based normalisation)
and saves a PNG of the middle slice of every channel:
  row 1  raw display (1-99.5 % contrast)
  row 2  what MAPS feeds the network by default: clip to [min, 99 % quantile], scale to 0-1
  row 3  the alternative of the authors' code for the antibody data: [0.75 % quantile, 99 % quantile]

Example: (in maps env, remember firstly cd /d C:\MAPS)
  python diagnose_maps_input.py "D:\\Zhengyang\\For MAPS\\From Yuan" --reference "D:\\Zhengyang\\For MAPS\\input\\no_bso.tif"
"""
import argparse
import os

import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def voxel_size(tf):
    """(z, y, x) in the file's unit from ImageJ metadata, None where missing."""
    z = (tf.imagej_metadata or {}).get("spacing")
    try:
        xr = tf.pages[0].tags["XResolution"].value
        yr = tf.pages[0].tags["YResolution"].value
        x, y = xr[1] / xr[0], yr[1] / yr[0]
    except (KeyError, ZeroDivisionError, TypeError):
        x = y = None
    unit = (tf.imagej_metadata or {}).get("unit", "?")
    return z, y, x, unit


def scaled(img, lo, hi):
    return np.clip((img.astype(np.float32) - lo) / (hi - lo + 1e-9), 0, 1)


def inspect(path, out_dir):
    name = os.path.basename(path)
    with tifffile.TiffFile(path) as tf:
        s = tf.series[0]
        print(f"\n=== {name}\n  shape {s.shape}  axes {s.axes}  dtype {s.dtype}")
        z, y, x, unit = voxel_size(tf)
        print(f"  voxel size z={z} y={y} x={x} ({unit})")
        img = np.squeeze(s.asarray())
    if img.ndim != 4:
        print(f"  !! expected 4 dimensions (z, channel, y, x) after squeezing, got {img.shape}")
        return
    ax = int(np.argmin(img.shape))                       # MAPS: channel axis = smallest axis
    print(f"  MAPS treats axis {ax} (length {img.shape[ax]}) as the channel axis")
    chans = [np.take(img, c, axis=ax) for c in range(img.shape[ax])]
    fig, axes = plt.subplots(3, len(chans), figsize=(5.5 * len(chans), 15), squeeze=False)
    for c, vol in enumerate(chans):
        q = np.quantile(vol, [0.0075, 0.5, 0.99, 0.995])
        mn, mx = vol.min(), vol.max()
        at_min = (vol == mn).mean() * 100
        print(f"  channel {c}: min {mn}  q0.75% {q[0]:.0f}  median {q[1]:.0f}  q99% {q[2]:.0f}  max {mx}"
              f"  voxels at min {at_min:.2f} %")
        mid = vol[vol.shape[0] // 2]
        rows = [(scaled(mid, *np.quantile(mid, [0.01, 0.995])), f"channel {c}: raw display"),
                (scaled(mid, mn, q[2]), f"channel {c}: MAPS default [min, q99%]"),
                (scaled(mid, q[0], q[2]), f"channel {c}: [q0.75%, q99%] (authors' alternative)")]
        for r, (im, title) in enumerate(rows):
            axes[r][c].imshow(im, cmap="gray", vmin=0, vmax=1)
            axes[r][c].set_title(title, fontsize=11)
            axes[r][c].axis("off")
    fig.suptitle(name, fontsize=12)
    fig.tight_layout()
    png = os.path.join(out_dir, os.path.splitext(name)[0] + "_check.png")
    fig.savefig(png, dpi=110)
    plt.close(fig)
    print(f"  saved {png}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="folder with the input .tif stacks")
    p.add_argument("--reference", default=None, help="a stack that MAPS segmented well, for comparison")
    p.add_argument("--out", default=None, help="where to save the PNGs (default: <folder>\\input_check)")
    args = p.parse_args()
    out_dir = args.out or os.path.join(args.folder, "input_check")
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(os.path.join(args.folder, f) for f in os.listdir(args.folder) if f.endswith(".tif"))
    if args.reference:
        files = [args.reference] + files
    for f in files:
        inspect(f, out_dir)


if __name__ == "__main__":
    main()
