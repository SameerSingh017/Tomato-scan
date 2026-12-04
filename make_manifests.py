"""
make_manifests.py - writes the lists of files in the training, validation and test partitions (Round-2 review, comment 6).
Uses the same list_images / split_data calls as training, so seed 42 reproduces the paper's partitions
(12,712 / 2,724 / 2,724 images). Paths are written relative to --data_dir with forward slashes.

    python make_manifests.py --data_dir tomato_dataset --seed 42
"""
import argparse
import csv
import os

from data import list_images, split_data

p = argparse.ArgumentParser()
p.add_argument("--data_dir", required=True)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out", default="splits")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
paths, labels, class_names = list_images(args.data_dir)
parts = dict(zip(["train", "val", "test"], split_data(paths, labels, seed=args.seed)))
fn = os.path.join(args.out, f"split_manifest_seed{args.seed}.csv")
with open(fn, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["partition", "class", "file"])
    for name, (pp, yy) in parts.items():
        for q, c in zip(pp, yy):
            w.writerow([name, class_names[c], os.path.relpath(q, args.data_dir).replace("\\", "/")])
print({k: len(v[0]) for k, v in parts.items()}, "->", fn)
