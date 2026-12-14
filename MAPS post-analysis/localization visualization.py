import argparse
import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import tifffile

from maps_protein_localization import load
from scipy import ndimage
from maps_protein_localization import CUBE, load
# sites = pd.read_csv(r"D:\Zhengyang\For MAPS\20260723_Shuwen\localization\final\bso_q0.998_sites.csv")

Assign_value = 2
Unassign_value = 1
# Change the two values to change the antibody mask contrast in figures


def main():
    p = argparse.ArgumentParser(description="3-channel zstack: pan, maps, antibody")
    p.add_argument("--raw", required=True)
    p.add_argument("--mask", required=True)
    p.add_argument("--sites",required=True)

    p.add_argument("--voxel-size", type=float, nargs=3, required=True, metavar=("Z", "Y", "X"),
                   help="expanded-sample micrometres")
    p.add_argument("--expansion-factor", type=float, default=14.8)
    p.add_argument("--trim-z", type=int, default=None,
                   help="slices MAPS removed at each end (default (raw_z-mask_z)/2) = 16")

    p.add_argument("--ab-channel", type=int, default=1)
    p.add_argument("--nhs-channel", type=int, default=0)

    p.add_argument("--out", required=True)
    p.add_argument("--save-aligned", action="store_true")

    args = p.parse_args()
    vox, ef = np.array(args.voxel_size), np.array(args.expansion_factor)

    ab, nhs, mask, trim = load(SimpleNamespace(raw = args.raw, mask = args.mask,trim_z = args.trim_z,
                                               ab_channel = args.ab_channel,nhs_channel = args.nhs_channel,save_aligned = True))

    sites = pd.read_csv(args.sites)
    x = np.rint(sites["x"].to_numpy()).astype(int)
    y = np.rint(sites["y"].to_numpy()).astype(int)
    z = np.rint(sites["z"].to_numpy()).astype(int)
    assigned = sites["mito_id"].to_numpy() > 0 # mito_id=-1 if not assigned in the datasheet

    thr = sites["threshold"].iloc[0]
    lab, n = ndimage.label(ab > thr, structure=CUBE)

    cluster_ids = sites["cluster_id"].to_numpy()
    cluster_visual = np.zeros(n + 1, dtype=np.uint16)
    cluster_visual[cluster_ids[~assigned]] = Unassign_value
    cluster_visual[cluster_ids[assigned]] = Assign_value
    visual = cluster_visual[lab]
    del lab
    # clusters = np.where(visual>0,ab,0)
    ch_assigned = np.where(visual == Assign_value,ab,0)
    ch_unassigned = np.where(visual == Unassign_value,ab,0)
    del ab
    stack = np.stack([nhs,mask,ch_assigned,ch_unassigned],axis= 1).astype(np.uint16) # zcyx, c=3
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    tifffile.imwrite(args.out, stack, imagej=True,metadata={"axes":"ZCYX"},compression="zlib")


if __name__ == "__main__":
    main()

    # thr = sites["threshold"].iloc[0]
    # lab, n = ndimage.label(ab > thr, structure=CUBE)
    #
    # del ab
    #
    # cluster_ids = sites["cluster_id"].to_numpy()
    # cluster_visual = np.zeros(n + 1, dtype=np.uint16)
    # cluster_visual[cluster_ids[~assigned]] = Unassign_value
    # cluster_visual[cluster_ids[assigned]] = Assign_value
    # visual = cluster_visual[lab]
    # stack = np.stack([nhs, mask, visual], axis=1).astype(np.uint16)  # zcyx, c=3
    # os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # tifffile.imwrite(args.out, stack, imagej=True, metadata={"axes": "ZCYX"}, compression="zlib")