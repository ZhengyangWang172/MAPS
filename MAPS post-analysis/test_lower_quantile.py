#!/usr/bin/env python3
"""

"""
import argparse
import os

import numpy as np
import tifffile
from scipy import ndimage

from MAPS.MitoTracker.predict.make_predictions import load_model_from_config, make_prediction, shorten_filename


def summarize(pred, label):
    mito = pred > 0
    lab, n = ndimage.label(mito, structure=np.ones((3, 3, 3), bool))
    sizes = np.bincount(lab.ravel())[1:]
    print(f"{label:>28}: mitochondrial voxels {100 * mito.mean():.2f} %, components {n}, "
          f">= 25000 voxels {(sizes >= 25000).sum()}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image", required=True, help="input stack (same file as in the JSON list)")
    p.add_argument("--model_path", required=True, help="folder that contains Run_1 ... Run_6")
    p.add_argument("--out", required=True, help="output folder for the test predictions")
    p.add_argument("--run", type=int, default=1, help="which model of the ensemble to use")
    p.add_argument("--nhs_channel", type=int, default=1, help="0-based channel index of the pan-staining")
    p.add_argument("--lower_quantiles", type=float, nargs="+", default=[0.0075],
                   help="lower normalisation quantile(s) to test; 0.0075 is the value in the authors' code")
    p.add_argument("--compare", default=None, help="existing prediction of the same image and run (default settings)")
    args = p.parse_args()

    if args.compare:
        summarize(tifffile.imread(args.compare), "default [min, q99%]")
    model = load_model_from_config(args.model_path, "Run", args.run)
    model_yaml = os.path.join(args.model_path, f"Run_{args.run}", "args.yaml")
    for q in args.lower_quantiles:
        pred = make_prediction(img_path=args.image, model=model, model_yaml=model_yaml,
                               patch_size=[32, 256, 256], stride=[16, 128, 128],
                               extract_channel=args.nhs_channel, threshold_file=None,
                               nhs_lower_threshold_quantile=q)
        out = os.path.join(args.out, f"Run_{args.run}_lowerq_{q:g}", shorten_filename(os.path.basename(args.image)))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tifffile.imwrite(out, pred.astype("uint8"), imagej=True, metadata={"axes": "ZYX"}, compression="zlib")
        summarize(pred, f"lower quantile {q:g}")
        print(f"{'':>28}  saved {out}", flush=True)


if __name__ == "__main__":
    main()
