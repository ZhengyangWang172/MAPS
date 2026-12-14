#!/usr/bin/env python3
"""
Coded based on the descriptions in paper: https://www.biorxiv.org/content/10.1101/2025.07.28.667278v1.full

Note: if you run the codes on Bewersdorf Lab work station, it's recommended to process the figures in MAPS environment
that involves all the required packages.

Protein localization in MAPS mitochondrial subcompartments.

Mask contrast labels (labeled by MAPS): 0 background, 1 IMS , 2 cristae, 3 matrix, 4 ambiguous.
Default: antibody channel 1, NHS channel 0 for raw figures; you need to make alterations to the codes if dissimilar.

Outputs per threshold run <run> (q<quantile>, t<threshold> or d<target density>):
  <name>_<run>_sites.csv   one row per binding site
  <name>_summary.csv       one row per run
  <name>_aligned.tif       (optional) NHS, antibody, mask cropped to the mask's z range
IBM distance: negative = matrix/cristae side. Distances in expanded um (`dist`, `dist_cj_um`) and real nm.
"""
import argparse
import os

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.segmentation import watershed
from sklearn.cluster import KMeans

LABELS = {0: "background", 1: "IMS", 2: "cristae", 3: "matrix", 4: "ambiguous"}
INNER_LABELS = [2, 3, 4]   # enclosed by the inner boundary membrane (IBM)
SPLIT_PERCENTILE = 99      # clusters larger than this size percentile are split with k-means
CJ_MIN_CRISTAE = 27        # cristae components smaller than this (voxels) are ignored for CJs
QUANTILE_DILATE = 5        # quantiles are computed in the mitochondria dilated by this many voxels
SUBDIV = 3                 # sampling points per voxel-face edge for IBM / CJ surfaces
CUBE = np.ones((3, 3, 3), bool)
FACE = ndimage.generate_binary_structure(3, 1)


def load(args):
    raw = np.squeeze(tifffile.imread(args.raw))
    ax = int(np.argmin(raw.shape))
    ab = np.take(raw, args.ab_channel, axis=ax)
    nhs = np.take(raw, args.nhs_channel, axis=ax) if args.save_aligned else None
    del raw
    mask = np.squeeze(tifffile.imread(args.mask)).astype(np.uint8)
    trim = args.trim_z if args.trim_z is not None else (ab.shape[0] - mask.shape[0]) // 2
    # remove the (default: 16) slices from two sides along z direction; this is similar to the preprocessing in MAPS
    ab = np.ascontiguousarray(ab[trim:trim + mask.shape[0]])
    assert ab.shape == mask.shape, f"raw {ab.shape} after trimming {trim} slices != mask {mask.shape}"
    if nhs is not None:
        nhs = nhs[trim:trim + mask.shape[0]]
    print(f"mask slice k == raw slice k+{trim}; analysing raw[{trim}:{trim + mask.shape[0]}]")
    return ab, nhs, mask, trim


# ---------------------------------------------------------------- binding sites
def split_cluster(coords, w, max_size, vox, depth=0):
    """Recursive 2-means split until every part is <= max_size voxels."""
    if len(coords) <= max_size or len(coords) < 4 or depth >= 10:
        return [(coords, w)]
    lbl = KMeans(2, n_init=3, random_state=0).fit(coords * vox, sample_weight=w).labels_
    if lbl.min() == lbl.max():
        return [(coords, w)]
    return [p for k in (0, 1) for p in split_cluster(coords[lbl == k], w[lbl == k], max_size, vox, depth + 1)]


def detect_sites(ab, thr, min_size, vox):
    lab, n = ndimage.label(ab > thr, structure=CUBE)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    ids = np.nonzero(sizes >= min_size)[0]
    ids = ids[ids > 0]
    if ids.size == 0:
        return pd.DataFrame()
    max_size = np.percentile(sizes[ids], SPLIT_PERCENTILE)
    objs = ndimage.find_objects(lab)
    rows = []
    for i in ids:
        sl = objs[i - 1]
        sub = lab[sl] == i
        coords = np.argwhere(sub) + [s.start for s in sl]
        w = np.clip(ab[sl][sub].astype(float) - thr, 1e-6, None)   # weight = intensity above threshold
        parts = split_cluster(coords, w, max_size, vox)
        for c, ww in parts:
            rows.append((i, len(parts) > 1, len(c), *((c * ww[:, None]).sum(0) / ww.sum())))
    print(f"  threshold {thr:.1f}: {ids.size} clusters -> {len(rows)} sites")
    return pd.DataFrame(rows, columns=["cluster_id", "was_split", "size_vox", "z", "y", "x"])


def cluster_density(ab, fg, thr, min_size):
    """Clusters (>= min_size voxels, centre inside a mitochondrion) per mitochondria voxel at threshold thr."""
    lab, n = ndimage.label(ab > thr, structure=CUBE)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    ids = np.nonzero(sizes >= min_size)[0]
    ids = ids[ids > 0]
    com = np.rint(ndimage.center_of_mass(lab > 0, lab, ids)).astype(int).reshape(-1, 3)
    return fg[tuple(com.T)].sum() / fg.sum()


def threshold_for_density(ab, fg, target, min_size, lo, hi, n_grid=40, n_refine=8):
    """Highest threshold with cluster_density >= target, as in the paper ('match the mean binding number per
    mitochondria voxel between antibodies'). Density is not monotonic in the threshold (clusters merge when it
    drops), so scan downwards on a grid, then refine between the last failing and the first passing value."""
    prev = hi
    for t in np.linspace(hi, lo, n_grid + 1):
        if cluster_density(ab, fg, t, min_size) >= target:
            ok, bad = t, prev
            for _ in range(n_refine):
                mid = (ok + bad) / 2
                ok, bad = (mid, bad) if cluster_density(ab, fg, mid, min_size) >= target else (ok, mid)
            print(f"  target density {target:g}: threshold {ok:.1f}")
            return ok
        prev = t
    print(f"  target density {target:g} not reached; using threshold {lo:.1f}")
    return lo


# ---------------------------------------------------------------- mitochondria + geometry
def build_instances(mask):
    """Instance map as in MAPS postprocess.find_mitos (opened inner structure as seeds + watershed)."""
    comp, _ = ndimage.label(mask > 0, structure=CUBE)
    inst = np.zeros(mask.shape, np.uint32)
    gid = 0
    for k, sl in enumerate(ndimage.find_objects(comp), start=1):
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
        ann = np.where(comp[sl] == k, mask[sl], 0)
        seeds, ns = ndimage.label(ndimage.binary_opening(ann > 1, structure=CUBE), structure=CUBE)
        if ns == 0:
            continue
        ws = watershed(-ndimage.distance_transform_cdt(seeds > 0), seeds, mask=ann > 0)
        view = inst[sl]
        view[ws > 0] = ws[ws > 0] + gid
        gid += ns
    print(f"{gid} mitochondrion instances")
    return inst


def surface_points(a, b, vox):
    """Sub-sampled points on the voxel faces between a-voxels and face-adjacent b-voxels (physical units)."""
    offs = (np.arange(SUBDIV) + 0.5) / SUBDIV - 0.5
    pts = []
    for ax in range(3):
        s0, s1 = [slice(None)] * 3, [slice(None)] * 3
        s0[ax], s1[ax] = slice(0, -1), slice(1, None)
        m = (a[tuple(s0)] & b[tuple(s1)]) | (b[tuple(s0)] & a[tuple(s1)])
        idx = np.argwhere(m).astype(float)
        idx[:, ax] += 0.5
        t = [d for d in range(3) if d != ax]
        o = np.zeros((SUBDIV ** 2, 3))
        o[:, t[0]], o[:, t[1]] = [g.ravel() for g in np.meshgrid(offs, offs, indexing="ij")]
        pts.append((idx[:, None, :] + o[None]).reshape(-1, 3))
    return np.concatenate(pts) * vox


def assign_sites(pos, inst, mask, vox, radius_um):
    """Site -> instance: the instance it lies in, else the nearest instance voxel within radius_um."""
    n, shape = len(pos), np.array(inst.shape)
    out = {k: np.full(n, -1, np.int64) for k in ("mito_id", "labels", "label_snapped")}
    out["assign_dist_um"] = np.full(n, np.nan)
    ri = np.clip(np.rint(pos).astype(int), 0, shape - 1)
    rv = np.ceil(radius_um / vox).astype(int) + 1
    for i, (r, p) in enumerate(zip(ri, pos)):
        if inst[tuple(r)]:
            out["mito_id"][i], out["assign_dist_um"][i] = inst[tuple(r)], 0.0
            out["labels"][i] = out["label_snapped"][i] = mask[tuple(r)]
            continue
        lo, hi = np.maximum(r - rv, 0), np.minimum(r + rv + 1, shape)
        nz = np.argwhere(inst[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] > 0) + lo
        if len(nz):
            d = np.linalg.norm((nz - p) * vox, axis=1)
            j = int(np.argmin(d))
            if d[j] <= radius_um:
                g = tuple(nz[j])
                out["mito_id"][i], out["assign_dist_um"][i] = inst[g], d[j]
                out["labels"][i], out["label_snapped"][i] = mask[tuple(r)], mask[g]
    return out


def evaluate_sites(mask, pos, vox, radius_um):
    inst = build_instances(mask)
    res = assign_sites(pos, inst, mask, vox, radius_um)
    res["dist"] = np.full(len(pos), np.nan)          # signed IBM distance, expanded um
    res["dist_cj_um"] = np.full(len(pos), np.nan)
    res["mito_touches_z_border"] = np.zeros(len(pos), bool)
    objs = ndimage.find_objects(inst)
    ri = np.clip(np.rint(pos).astype(int), 0, np.array(mask.shape) - 1)
    for m in np.unique(res["mito_id"][res["mito_id"] > 0]):
        sl = objs[m - 1]
        res["mito_touches_z_border"][res["mito_id"] == m] = sl[0].start == 0 or sl[0].stop == mask.shape[0]
        lo = np.array([max(s.start - 1, 0) for s in sl])
        csl = tuple(slice(a, s.stop + 1) for a, s in zip(lo, sl))
        inst_c = inst[csl] == m
        lab_c = np.where(inst_c, mask[csl], 0)
        idx = np.nonzero(res["mito_id"] == m)[0]
        q = (pos[idx] - lo) * vox
        # Fig. 3E: signed distance to the IBM
        inner = inst_c & np.isin(lab_c, INNER_LABELS)
        d = cKDTree(surface_points(inner, ~inner, vox)).query(q)[0]
        r = ri[idx]
        is_in = (inst[r[:, 0], r[:, 1], r[:, 2]] == m) & np.isin(mask[r[:, 0], r[:, 1], r[:, 2]], INNER_LABELS)
        res["dist"][idx] = np.where(is_in, -d, d)
        # Fig. 3F: distance to the nearest cristae junction (cristae | IMS interface)
        cl, _ = ndimage.label(lab_c == 2, structure=CUBE)
        keep = np.bincount(cl.ravel()) >= CJ_MIN_CRISTAE
        keep[0] = False
        cj = surface_points(keep[cl], lab_c == 1, vox)
        if len(cj):
            res["dist_cj_um"][idx] = cKDTree(cj).query(q)[0]
    return res


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True)
    p.add_argument("--mask", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--voxel-size", type=float, nargs=3, required=True, metavar=("Z", "Y", "X"),
                   help="expanded-sample micrometres")
    p.add_argument("--expansion-factor", type=float, default=14.8)
    p.add_argument("--trim-z", type=int, default=None, help="slices MAPS removed at each end (default (raw_z-mask_z)/2)")
    p.add_argument("--ab-channel", type=int, default=1)
    p.add_argument("--nhs-channel", type=int, default=0)
    p.add_argument("--quantile", type=float, nargs="+", default=None,
                   help="intensity quantile(s) within the (dilated) mitochondria; default 0.99")
    p.add_argument("--threshold", type=float, nargs="+", default=None, help="absolute intensity threshold(s)")
    p.add_argument("--target-density", type=float, nargs="+", default=None,
                   help="clusters per mitochondria voxel (summary column 'density'); threshold found by "
                        "bisection, to match densities between antibodies")
    p.add_argument("--min-size", type=int, default=2, help="minimum cluster size (voxels)")
    p.add_argument("--assign-radius-nm", type=float, default=30.0, help="max distance (real nm) to a mitochondrion")
    p.add_argument("--save-aligned", action="store_true", help="write NHS/antibody/mask stack cropped to the mask")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    name = args.name or os.path.splitext(os.path.basename(args.raw))[0]
    vox, ef = np.array(args.voxel_size), args.expansion_factor

    ab, nhs, mask, trim = load(args)
    if args.save_aligned:
        tifffile.imwrite(os.path.join(args.out, f"{name}_aligned.tif"),
                         np.stack([nhs, ab, mask], axis=1).astype(np.uint16), imagej=True, metadata={"axes": "ZCYX"})

    fg = mask > 0
    vals = ab[ndimage.binary_dilation(fg, structure=FACE, iterations=QUANTILE_DILATE)]
    runs = [(f"t{t:g}", t) for t in (args.threshold or [])]
    lo, hi = float(np.quantile(vals, 0.5)), float(vals.max())
    runs += [(f"d{d:g}", threshold_for_density(ab, fg, d, args.min_size, lo, hi)) for d in (args.target_density or [])]
    if args.quantile or not runs:
        qs = args.quantile or [0.99]
        runs += [(f"q{q:g}", float(t)) for q, t in zip(qs, np.quantile(vals, qs))]
    del vals

    tables, density = [], {}
    for tag, thr in runs:
        d = detect_sites(ab, thr, args.min_size, vox)
        density[tag] = cluster_density(ab, fg, thr, args.min_size)
        if len(d):
            tables.append(d.assign(run=tag, threshold=thr))
    sites = pd.concat(tables, ignore_index=True)
    del ab

    res = evaluate_sites(mask, sites[["z", "y", "x"]].to_numpy(float), vox, args.assign_radius_nm * ef / 1000)
    sites = sites.assign(**res)
    sites["z_raw"] = sites.z + trim
    sites["assign_dist_nm"] = sites.assign_dist_um / ef * 1000
    sites["dist_ibm_nm"] = sites.dist / ef * 1000
    sites["dist_cj_nm"] = sites.dist_cj_um / ef * 1000
    sites["compartment"] = sites.labels.map(LABELS).fillna("unassigned")
    sites["compartment_snapped"] = sites.label_snapped.map(LABELS).fillna("unassigned")

    summary = []
    for tag, thr in runs:
        d = sites[sites.run == tag]
        d.to_csv(os.path.join(args.out, f"{name}_{tag}_sites.csv"), index=False)
        a = d[d.mito_id > 0]
        inside = a[a.labels > 0]
        row = {"run": tag, "threshold": thr, "n_sites": len(d), "n_assigned": len(a),
               "n_mitos": a.mito_id.nunique(), "n_inside_mito": len(inside), "density": density[tag]}
        row.update({f"frac_{LABELS[k]}": (inside.labels == k).mean() for k in (1, 2, 3, 4)})
        row.update(median_dist_ibm_nm=a.dist_ibm_nm.median(), median_dist_cj_nm=a.dist_cj_nm.median())
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(args.out, f"{name}_summary.csv"), index=False)
    print(summary.round(3).T.to_string())


if __name__ == "__main__":
    main()
