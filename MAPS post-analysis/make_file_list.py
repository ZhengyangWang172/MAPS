#!/usr/bin/env python3
"""
Write the JSON file list that MAPS make_predictions.py expects (--files) for images in a folder.

  python make_file_list.py "D:\\Zhengyang\\For MAPS\\From Yuan"
      -> D:\\Zhengyang\\For MAPS\\From Yuan\\files.json with every *.tif in that folder

  python make_file_list.py "D:\\...\\From Yuan" --pattern "Mic60*.tif" --out files_mic60.json
"""
import argparse
import glob
import json
import os

p = argparse.ArgumentParser()
p.add_argument("folder", help="folder containing the raw images")
p.add_argument("--pattern", default="*.tif", help='file pattern, e.g. "*.tif" or "COXIV*.tif"')
p.add_argument("--out", default="files.json", help="JSON file name, written into the folder")
args = p.parse_args()

folder = os.path.abspath(args.folder)
names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(folder, args.pattern)))
entries = [{"file_name": n, "input_file_path": folder.replace("\\", "/")} for n in names]
out = os.path.join(folder, args.out)
with open(out, "w", encoding="utf-8") as fh:
    json.dump(entries, fh, indent=2, ensure_ascii=False)
print(f"{len(entries)} files -> {out}")
for n in names:
    print("  " + n)
