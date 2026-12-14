"""
Mitochondrial morphology from MAPS mask: Fig. 2, Fig. 4, Fig. S3 of the MAPS paper
(bioRxiv 10.1101/2025.07.28.667278), as well as the mean width of intermembrane space (IMS).

This is coded based on the description in the paper.

Example
  python mito_morphology_full.py --mask "...\\Postprocessed\\cell.tif" --voxel-size 0.2479 0.1005 0.1005 ^
      --expansion-factor 14.8 --out "...\\morphology" --name cell
"""
import argparse
import os
import time
from collections import deque

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from skimage.draw import line_aa
from skimage.measure import label as label_2d
from skimage.morphology import skeletonize
from skimage.segmentation import find_boundaries

from maps_protein_localization import build_instances

LABELS = {1: "intermembrane", 2: "cristae", 3: "matrix", 4: "ambiguous"}
INNER = (2, 3, 4)                 # labels enclosed by the inner boundary membrane
PRUNE_STEPS = (10, 20, 25)        # side-branch pruning lengths in skeleton pixels; 25 is repeated until stable
EXTEND_PIXELS = 10                # end points are extended along the direction of the last 10 skeleton pixels
PATH_SMOOTH = 5                   # branch lengths along a 5-voxel moving average of the skeleton path
MIN_CRISTA_BOUNDARY_PX = 5        # cristae outlines with < 5 pixels are ignored
MIN_CRISTA_COMPONENT_VOX = 27     # cristae components counted only if > 27 voxels
AUTHORS_ISO_UM = 0.1              # resamples to 0.1 um before counting boundary voxels
CONVEX_MAX_REACH = 3.0            # leaf-visibility removal only for side branches reaching < 3x the junction radius
SIDEWALL_MAX_TILT = 0.3           # IMS width only where |normal_z| < 0.3 (membrane normal within ~17 deg of x-y)
CUBE = np.ones((3, 3, 3), bool)
OFFSETS = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]


class EmptySkeleton(Exception):
    """Removed voxels (happens for small, compact inner structures)."""

def neighbours(points, p):
    # 26-neighbours of voxel p that belong to the set `points`.
    z, y, x = p
    return [q for q in ((z + a, y + b, x + c) for a, b, c in OFFSETS) if q in points]


def connected_groups(points):
    # Split a set of voxels into 26-connected groups
    left, groups = set(points), []
    while left:
        start = left.pop()
        group, queue = {start}, deque([start])
        while queue:
            for q in neighbours(left, queue.popleft()):
                left.discard(q)
                group.add(q)
                queue.append(q)
        groups.append(group)
    return groups


def largest_group(points):
    return max(connected_groups(points), key=len)


def step_length(p, q, vox):
    return float(np.linalg.norm((np.array(p) - np.array(q)) * vox))


def line_inside(p, q, inside):
    """True if the straight line from voxel p to voxel q stays inside the boolean array `inside`."""
    p, q = np.array(p, float), np.array(q, float)
    n = int(np.ceil(np.abs(q - p).max() * 4)) + 1
    pts = np.rint(p + np.linspace(0, 1, n)[:, None] * (q - p)).astype(int)
    return bool(inside[pts[:, 0], pts[:, 1], pts[:, 2]].all())


def gini(values):
    x = np.sort(np.asarray(values, float))
    n = len(x)
    return 2 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum()) - (n + 1) / n


# skeleton
def decompose(points):
    """Split a skeleton into junction clusters, end voxels and branches (simple paths between them)."""
    degree = {p: len(neighbours(points, p)) for p in points}
    junction_vox = {p for p, d in degree.items() if d >= 3}
    ends = {p for p, d in degree.items() if d <= 1}
    clusters = connected_groups(junction_vox)
    cluster_of = {p: i for i, c in enumerate(clusters) for p in c}
    branches = []
    for vox_set in connected_groups(points - junction_vox):
        # order the voxels of the branch: start at a voxel with at most one neighbour inside the branch
        inner_deg = {p: len(neighbours(vox_set, p)) for p in vox_set}
        start = min(vox_set, key=lambda p: (inner_deg[p], p))
        path, seen = [start], {start}
        while True:
            nxt = [q for q in neighbours(vox_set, path[-1]) if q not in seen]
            if not nxt:
                break
            path.append(nxt[0])
            seen.add(nxt[0])
        attached = []                     # (cluster, branch end that touches it)
        for end in ([path[0]] if len(path) == 1 else [path[0], path[-1]]):
            for c in sorted({cluster_of[q] for q in neighbours(junction_vox, end)}):
                if len(attached) < 2 and (c, end) not in attached:
                    attached.append((c, end))
                    if len(path) > 1:
                        break
        branches.append({"voxels": vox_set, "path": path, "attached": attached,
                         "clusters": [c for c, _ in attached],
                         "leaf": [p for p in dict.fromkeys((path[0], path[-1])) if p in ends]})
    stubs = [b for b in branches if not b["leaf"] and len(b["attached"]) == 1]
    for b in stubs:
        clusters[b["attached"][0][0]] |= b["voxels"]
    branches = [b for b in branches if not (not b["leaf"] and len(b["attached"]) == 1)]
    n_incident = [0] * len(clusters)
    for b in branches:
        for c in b["clusters"]:
            n_incident[c] += 1
    return {"branches": branches, "clusters": clusters, "n_incident": n_incident, "ends": ends}


def smooth_path(path):
    """Moving average along the path: removes the zig-zag between neighbouring voxel layers (end points kept)."""
    p = np.array(path, float)
    if len(p) < PATH_SMOOTH:
        return p
    k = np.ones(PATH_SMOOTH) / PATH_SMOOTH
    return np.stack([np.convolve(np.pad(p[:, i], PATH_SMOOTH // 2, mode="edge"), k, "valid") for i in range(3)], 1)


def branch_length(b, g, vox):
    """Physical length of a branch, including the step into the junction cluster(s) it is attached to."""
    length = float(np.linalg.norm(np.diff(smooth_path(b["path"]), axis=0) * vox, axis=1).sum())
    for c, end in b["attached"]:
        length += min(step_length(end, q, vox) for q in g["clusters"][c])
    return length


def main_trunk(g, vox):
    """Branches on the longest path between two end points (Dijkstra on the small branch graph)."""
    nodes = {}
    edges = []
    for i, b in enumerate(g["branches"]):
        ends_of_b = [("c", c) for c in b["clusters"]] + [("e", p) for p in b["leaf"]]
        if len(ends_of_b) == 2:               # a lone voxel or a ring without junction has no trunk
            edges.append((ends_of_b[0], ends_of_b[1], branch_length(b, g, vox), i))
            for n in ends_of_b:
                nodes.setdefault(n, [])
    for a, b, w, i in edges:
        nodes[a].append((b, w, i))
        nodes[b].append((a, w, i))
    leaves = [n for n in nodes if n[0] == "e"]
    best, best_set = -1.0, set()
    for src in leaves:
        dist, via, todo = {src: 0.0}, {src: set()}, [(0.0, src)]
        while todo:
            todo.sort(key=lambda t: t[0])
            d, n = todo.pop(0)
            if d > dist.get(n, np.inf):
                continue
            for m, w, i in nodes[n]:
                if d + w < dist.get(m, np.inf):
                    dist[m], via[m] = d + w, via[n] | {i}
                    todo.append((d + w, m))
        for dst in leaves:
            if dst != src and dist.get(dst, -1) > best:
                best, best_set = dist[dst], via[dst]
    return best_set


def build_skeleton(own, filled, vox):
    points = {tuple(p) for p in np.argwhere(skeletonize(filled) > 0)}
    if not points:
        raise EmptySkeleton
    points = largest_group(points)
    radius = ndimage.distance_transform_edt(own, sampling=vox)       # distance to the outside (expanded um)
    # 1) prune short side branches (10, 20, then 25 px); the main trunk is kept
    def prune(points, t):
        g = decompose(points)
        trunk = main_trunk(g, vox)
        short = [b for i, b in enumerate(g["branches"])
                 if i not in trunk and b["leaf"] and b["clusters"] and len(b["voxels"]) < t]
        for b in short:
            points = points - b["voxels"]
        return points, len(short) > 0
    for t in PRUNE_STEPS:
        points, _ = prune(points, t)
    changed = True
    while changed:
        points, changed = prune(points, PRUNE_STEPS[-1])
    # 2) remove side branches whose leaf sees another leaf through the mitochondrion (bulges), and
    #    small loops caused by holes (chords across the loop all inside the mask -> artefact)
    while True:
        g = decompose(points)
        trunk = main_trunk(g, vox)
        leaves = [p for b in g["branches"] for p in b["leaf"]]
        drop = None
        for i, b in enumerate(g["branches"]):
            if i in trunk or not b["leaf"] or not b["clusters"]:
                continue
            leaf = b["leaf"][0]
            r_junction = max(radius[q] for q in g["clusters"][b["clusters"][0]])
            if branch_length(b, g, vox) + radius[leaf] > CONVEX_MAX_REACH * r_junction:
                continue
            if any(line_inside(leaf, q, own) for q in leaves if q != leaf):
                drop = b
                break
        if drop is None:
            drop = loop_artefact(g, own)
        if drop is None:
            return points, g
        points = points - drop["voxels"]


def loop_chords_inside(cycle, own, n_chords=6):
    """True if chords between opposite points of a closed path all stay inside the mitochondrion."""
    n = len(cycle)
    return all(line_inside(cycle[k], cycle[(k + n // 2) % n], own)
               for k in np.linspace(0, n // 2, n_chords, endpoint=False).astype(int))


def loop_artefact(g, own):
    """A branch that closes a loop (self-loop, or a parallel branch) through solid mitochondrion."""
    by_pair = {}
    for b in g["branches"]:
        c = b["clusters"]
        if b["leaf"] or len(c) != 2:
            continue
        if c[0] == c[1]:
            if loop_chords_inside(b["path"], own):
                return b
        else:
            by_pair.setdefault(tuple(sorted(c)), []).append(b)
    for parallel in by_pair.values():
        if len(parallel) >= 2:
            short, long_ = sorted(parallel, key=lambda b: len(b["voxels"]))[:2]
            if loop_chords_inside(short["path"] + long_["path"][::-1], own):
                return long_
    return None


def extend_ends(g, own, vox):
    """Extend every end point along its last 10 skeleton pixels until it leaves the mitochondrion."""
    samples, total = [], 0.0
    step = 0.25 * float(vox.min())
    for b in g["branches"]:
        for leaf in b["leaf"]:
            path = b["path"] if b["path"][0] == leaf else b["path"][::-1]
            ref = path[min(EXTEND_PIXELS, len(path) - 1)]
            direction = (np.array(leaf) - np.array(ref)) * vox
            if np.linalg.norm(direction) == 0:
                continue
            direction /= np.linalg.norm(direction)
            start, length = np.array(leaf) * vox, 0.0
            while True:
                pos = start + (length + step) * direction
                idx = np.rint(pos / vox).astype(int)
                if not own[tuple(idx)]:
                    break
                length += step
                samples.append(pos)
            total += length
    return total, np.array(samples).reshape(-1, 3)


# measurement
def surface_area(own, vox):
    iso = ndimage.zoom(own.astype(np.uint8), vox / AUTHORS_ISO_UM, order=0)
    return find_boundaries(iso).sum() * AUTHORS_ISO_UM ** 2


def planar_intercristae(lab, vox):
    pairs = []
    for z, sl in enumerate(lab):
        outline = label_2d(find_boundaries(sl == 2, connectivity=1, mode="inner"))
        groups = [np.stack(v, axis=1) for k, v in ndimage.value_indices(outline, ignore_value=0).items()]
        groups = [g for g in groups if len(g) >= MIN_CRISTA_BOUNDARY_PX]
        if len(groups) < 2:
            continue
        for i, g in enumerate(groups):
            others = np.concatenate([o for j, o in enumerate(groups) if j != i])
            d = cdist(g, others)
            k = np.unravel_index(np.argmin(d), d.shape)
            p1, p2 = g[k[0]], others[k[1]]
            rr, cc, _ = line_aa(p1[0], p1[1], p2[0], p2[1])
            if np.any(sl[rr, cc] < 2):
                continue
            pairs.append((z, p1[0], p1[1], p2[0], p2[1], d[k] * float(vox[1:].mean())))
    return pairs


def planar_ims_width(lab, vox):
    smooth = ndimage.gaussian_filter((lab > 0).astype(np.float32), sigma=(0.5, 1.0, 1.0), mode="constant")
    gz, gy, gx = np.gradient(smooth, *vox)
    tilt = np.abs(gz) / np.sqrt(gz ** 2 + gy ** 2 + gx ** 2 + 1e-12)
    widths = []
    for z, sl in enumerate(lab):
        omm = np.argwhere(find_boundaries(sl > 0, connectivity=1, mode="inner"))
        ibm = np.argwhere(find_boundaries(sl > 1, connectivity=1, mode="inner"))
        if len(ibm):                                      # slices that contain inner structure
            omm = omm[tilt[z, omm[:, 0], omm[:, 1]] < SIDEWALL_MAX_TILT]
            widths.append(cKDTree(ibm).query(omm)[0] * float(vox[1:].mean()))
    return np.concatenate(widths)


def measure_mitochondrion(own, lab, vox, ef):
    r = {}
    v_vox = float(np.prod(vox))
    counts = {name: int((lab == k).sum()) for k, name in LABELS.items()}
    n_all = int(own.sum())
    inner_n = counts["cristae"] + counts["matrix"] + counts["ambiguous"]
    r["volume_um3"] = n_all * v_vox / ef ** 3
    for name, n in counts.items():
        r[name + "_volume_um3"] = n * v_vox / ef ** 3
    r["cristae_perc"] = counts["cristae"] / n_all
    r["cristae_perc_inner"] = counts["cristae"] / inner_n
    r["amb_perc"] = counts["ambiguous"] / n_all
    r["amb_perc_inner"] = counts["ambiguous"] / inner_n
    r["intermembrane_perc"] = counts["intermembrane"] / n_all
    r["intermembrane_perc_inner"] = counts["intermembrane"] / inner_n
    sizes = np.bincount(ndimage.label(lab == 2)[0].ravel())[1:]
    r["n_cristae_components"] = int((sizes > MIN_CRISTA_COMPONENT_VOX).sum())

    # surface area, sphericity, MCI
    area = surface_area(own, vox)
    v_exp = n_all * v_vox
    r["surface_area_um2"] = area / ef ** 2
    r["sphericity"] = np.pi ** (1 / 3) * (6 * v_exp) ** (2 / 3) / area
    r["mci"] = np.sqrt(area ** 3 / (16 * np.pi ** 2 * v_exp ** 2))

    # skeleton: length, branching and end points, diameter
    factor = vox / vox.min()
    own_iso = ndimage.zoom(own.astype(np.uint8), factor, order=0) > 0
    inner = own & np.isin(lab, INNER)
    filled = ndimage.binary_fill_holes(ndimage.binary_dilation(inner, structure=CUBE))   # close small holes
    inner_iso = ndimage.zoom(filled.astype(np.uint8), factor, order=0) > 0
    vox_iso = vox * np.array(own.shape) / np.array(own_iso.shape)
    points, g = build_skeleton(own_iso, inner_iso, vox_iso)
    ext_len, ext_pts = extend_ends(g, own_iso, vox_iso)
    length_exp = sum(branch_length(b, g, vox_iso) for b in g["branches"]) + ext_len
    n_branch = sum(1 for n in g["n_incident"] if n >= 3)
    n_end = len(g["ends"]) if len(points) > 1 else 0
    n_end_clamped = max(n_end, 2)
    r["skeleton_voxels"] = len(points)
    r["length_um"] = length_exp / ef
    r["skeleton_extension_um"] = ext_len / ef
    r["n_branching_points"] = n_branch
    r["n_end_points"] = n_end
    r["n_branches"] = n_branch + n_end_clamped - 1
    r["length_per_branch_um"] = r["length_um"] / r["n_branches"]
    r["branch_point_ratio"] = n_branch / (n_branch + n_end_clamped)
    skel_um = np.array(sorted(points), float) * vox_iso
    skel = cKDTree(np.concatenate([skel_um, ext_pts]))
    boundary = np.argwhere(find_boundaries(own, mode="inner")) * vox   # outer-membrane voxels
    r["diameter_nm"] = 2 * skel.query(boundary)[0].mean() / ef * 1000

    r["diameter_cyl_nm"] = 2 * np.sqrt(v_exp / (np.pi * length_exp)) / ef * 1000 if length_exp > 0 else np.nan

    pairs = planar_intercristae(lab, vox)
    d = np.array([p[-1] for p in pairs])
    r["intercristae_dist_nm"] = d.mean() / ef * 1000 if len(d) else np.nan
    r["n_intercristae_pairs"] = len(d)

    # IMS width
    r["ims_width_nm"] = planar_ims_width(lab, vox).mean() / ef * 1000
    skel_vox = np.clip(np.rint(skel_um / vox).astype(int), 1, np.array(own.shape) - 2)
    return r, {tuple(p) for p in skel_vox}, pairs

def cell_summary(table):
    vol = table["volume_um3"].to_numpy()
    s = {"n_mitochondria": len(table), "total_mito_volume_um3": vol.sum(),
         "gini_volume": gini(vol),
         "ambiguous_perc_total": table["ambiguous_volume_um3"].sum() / vol.sum(),
         "pct_mitos_0branch_2ends": 100 * ((table.n_branching_points == 0) & (table.n_end_points <= 2)).mean(),
         "pct_mitos_more_than_5_ends": 100 * (table.n_end_points > 5).mean()}
    for col in ["volume_um3", "cristae_perc_inner", "amb_perc", "intercristae_dist_nm", "length_um",
                "diameter_nm", "sphericity", "n_branching_points", "n_end_points",
                "length_per_branch_um", "ims_width_nm"]:
        s[col + "_mean"] = table[col].mean()
        s[col + "_sd"] = table[col].std()
        s[col + "_median"] = table[col].median()
    return s

# The most difficult part is the skeleton recognition, which is vaguer in many aspects.
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mask", required=True, help="MAPS mask after majority vote + postprocessing (values 0-4)")
    p.add_argument("--voxel-size", type=float, nargs=3, required=True, metavar=("Z", "Y", "X"),
                   help="voxel size in expanded micrometres")
    p.add_argument("--expansion-factor", type=float, default=14.8)
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--name", required=True, help="prefix of the output files")
    p.add_argument("--save-skeleton", action="store_true", help="write the pruned skeletons as a tif")
    args = p.parse_args()

    name = args.name
    os.makedirs(args.out, exist_ok=True)
    vox, ef = np.array(args.voxel_size, float), args.expansion_factor
    mask = tifffile.imread(args.mask)
    inst = build_instances(mask)
    skeleton_img = np.zeros(mask.shape, np.uint16) if args.save_skeleton else None

    rows, pair_rows, skipped, t0 = [], [], [], time.time()
    for m, sl in enumerate(ndimage.find_objects(inst), start=1):
        lo = np.array([s.start - 1 for s in sl])
        own = np.pad(inst[sl] == m, 1)
        lab = np.where(own, np.pad(mask[sl], 1), 0)
        try:
            r, points, pairs = measure_mitochondrion(own, lab, vox, ef)
        except EmptySkeleton:
            skipped.append(m)
            print(f"  skipped mitochondrion {m} (z0 {lo[0]}, y0 {lo[1]}, x0 {lo[2]}, {own.sum()} voxels): "
                  f"empty skeleton", flush=True)
            continue
        # MAPS clears 5 px at the x-y borders, so only the first / last slice can cut a mitochondrion
        r = {"mito_id": m, "z0": int(lo[0]), "y0": int(lo[1]), "x0": int(lo[2]),
             "touches_z_border": sl[0].start == 0 or sl[0].stop == mask.shape[0], **r}
        rows.append(r)
        for z, y1, x1, y2, x2, d in pairs:
            pair_rows.append({"mito_id": m, "z": z + lo[0], "y1": y1 + lo[1], "x1": x1 + lo[2],
                              "y2": y2 + lo[1], "x2": x2 + lo[2], "dist_nm": d / ef * 1000})
        if skeleton_img is not None:
            for q in points:
                skeleton_img[tuple(np.array(q) + lo)] = m
        if len(rows) % 25 == 0:
            print(f"  {len(rows)} mitochondria measured, {time.time() - t0:.0f} s", flush=True)

    table = pd.DataFrame(rows)
    table.insert(0, "source", os.path.basename(args.mask))
    table.to_csv(os.path.join(args.out, name + "_mitochondria.csv"), index=False)
    pd.DataFrame(pair_rows).to_csv(os.path.join(args.out, name + "_intercristae_pairs.csv"), index=False)
    summary = pd.DataFrame([{"source": os.path.basename(args.mask), **cell_summary(table),
                             "n_skipped_empty_skeleton": len(skipped)}])
    summary.to_csv(os.path.join(args.out, name + "_cell_summary.csv"), index=False)
    if skeleton_img is not None:
        tifffile.imwrite(os.path.join(args.out, name + "_skeleton.tif"), skeleton_img, imagej=True,
                         metadata={"axes": "ZYX"}, compression="zlib")
    print(summary.T.to_string(header=False))
    if skipped:
        print(f"skipped {len(skipped)} mitochondria with an empty skeleton: {skipped}")

if __name__ == "__main__":
    main()
