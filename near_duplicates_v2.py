"""
near_duplicates_v2.py - near-duplicate analysis between TRAIN and TEST (Round-2 review, comment 4).

Extends leakage_check.py:
  * every TRAIN image is hashed in its 8 flip/rotation variants (dihedral group), so flipped and rotated
    copies are found as well; the TEST image is hashed once, unchanged
  * accuracy / macro F1 of the saved per-image predictions at several Hamming thresholds, with and without
    the requirement that the matching train image has the same class (a different-class match is a hash
    collision, not a duplicate)
  * example pairs for each distance (test image | matching train image, shown in the variant that matched)
No model and no TensorFlow are needed: it reads predictions_<model>.npz written by analysis.py.
The split below is the same code as data.py (list_images / split_data), copied so that TensorFlow is not imported.

    python near_duplicates_v2.py --data_dir tomato_dataset --pred_dir analysis_out
"""
import argparse
import csv
import os

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from stats_utils import min_hamming

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def list_images(data_dir):  # identical to data.list_images
    class_names = sorted(d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)))
    paths, labels = [], []
    for idx, cls in enumerate(class_names):
        folder = os.path.join(data_dir, cls)
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(IMAGE_EXTS):
                paths.append(os.path.join(folder, fname))
                labels.append(idx)
    return np.array(paths), np.array(labels), class_names


def split_data(paths, labels, val_size=0.15, test_size=0.15, seed=42):  # identical to data.split_data
    p_train, p_tmp, y_train, y_tmp = train_test_split(
        paths, labels, test_size=val_size + test_size, stratify=labels, random_state=seed)
    rel_test = test_size / (val_size + test_size)
    p_val, p_test, y_val, y_test = train_test_split(
        p_tmp, y_tmp, test_size=rel_test, stratify=y_tmp, random_state=seed)
    return (p_train, y_train), (p_val, y_val), (p_test, y_test)


def variant(img, k):
    """k = 0..7: identity, rot90, rot180, rot270, then the same four after a horizontal flip."""
    if k >= 4:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    return img.rotate(90 * (k % 4), expand=True) if k % 4 else img


def dhash_img(img, size=8):
    a = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--pred_dir", default="analysis_out", help="folder with predictions_<model>.npz")
    p.add_argument("--models", nargs="+", default=["vgg16", "resnet50"])
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--thresholds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 8])
    p.add_argument("--examples_per_distance", type=int, default=3)
    p.add_argument("--out", default="analysis_out")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paths, labels, class_names = list_images(args.data_dir)
    (p_tr, y_tr), _, (p_te, y_te) = split_data(paths, labels, seed=args.split_seed)
    short = [c.replace("Tomato___", "").replace("_", " ") for c in class_names]
    C = len(class_names)

    print("Hashing test images (1 variant) and train images (8 variants) ...")
    h_te = np.array([dhash_img(Image.open(q)) for q in p_te], dtype=np.uint64)
    h_tr = np.zeros((len(p_tr), 8), dtype=np.uint64)
    for i, q in enumerate(p_tr):
        im = Image.open(q).convert("L")
        for k in range(8):
            h_tr[i, k] = dhash_img(variant(im, k))

    best_d = np.full(len(p_te), 999, dtype=np.int32)
    best_i = np.zeros(len(p_te), dtype=np.int64)
    best_k = np.zeros(len(p_te), dtype=np.int64)
    for k in range(8):
        d, idx = min_hamming(h_te, np.ascontiguousarray(h_tr[:, k]))
        better = d < best_d
        best_d[better], best_i[better], best_k[better] = d[better], idx[better], k
    same = y_tr[best_i] == y_te

    with open(os.path.join(args.out, "near_duplicates_v2.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_image", "nearest_train_image", "hamming_distance", "variant", "same_class"])
        for i in np.where(best_d <= max(args.thresholds))[0]:
            w.writerow([p_te[i], p_tr[best_i[i]], int(best_d[i]), int(best_k[i]), bool(same[i])])

    print("\nDistance distribution (nearest train image over 8 variants):")
    print(f"  {'d':>3s} {'all':>5s} {'same class':>11s} {'via flip/rot only':>18s}")
    for d in range(0, max(args.thresholds) + 1):
        m = best_d == d
        print(f"  {d:3d} {int(m.sum()):5d} {int((m & same).sum()):11d} {int((m & (best_k > 0)).sum()):18d}")

    rows = []
    for name in args.models:
        z = np.load(os.path.join(args.pred_dir, f"predictions_{name}.npz"), allow_pickle=True)
        assert (z["y_true"] == y_te).all(), "prediction order differs from split_data(); check --split_seed / --data_dir"
        yp = z["y_pred"]
        for t in args.thresholds:
            for mode, flag in [("any class", best_d <= t), ("same class only", (best_d <= t) & same)]:
                keep = ~flag
                rows.append([name, t, mode, int(flag.sum()), int(keep.sum()),
                             round(float((yp[keep] == y_te[keep]).mean()), 4),
                             round(float(f1_score(y_te[keep], yp[keep], labels=list(range(C)),
                                                  average="macro", zero_division=0)), 4)])
    print("\nAccuracy and macro F1 without the flagged test images")
    print(f"  {'model':9s} {'d<=':>4s} {'criterion':16s} {'flagged':>8s} {'kept':>6s} {'acc':>7s} {'F1':>7s}")
    for r in rows:
        print(f"  {r[0]:9s} {r[1]:4d} {r[2]:16s} {r[3]:8d} {r[4]:6d} {r[5]:7.4f} {r[6]:7.4f}")
    with open(os.path.join(args.out, "near_duplicates_thresholds.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "threshold", "criterion", "flagged", "kept", "accuracy", "macro_f1"])
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dists = [d for d in range(0, 7) if (best_d == d).any()]
    n = args.examples_per_distance
    if dists:
        fig, axes = plt.subplots(len(dists), 2 * n, figsize=(2 * n * 1.6, len(dists) * 1.7), squeeze=False)
        for r, d in enumerate(dists):
            pick = np.where(best_d == d)[0][:n]
            for c in range(n):
                for a in (axes[r, 2 * c], axes[r, 2 * c + 1]):
                    a.axis("off")
                if c < len(pick):
                    i = pick[c]
                    axes[r, 2 * c].imshow(Image.open(p_te[i]).convert("RGB"))
                    axes[r, 2 * c + 1].imshow(variant(Image.open(p_tr[best_i[i]]).convert("RGB"), int(best_k[i])))
                    axes[r, 2 * c].set_title(f"d={d} test: {short[y_te[i]][:12]}", fontsize=6)
                    axes[r, 2 * c + 1].set_title(f"train: {short[y_tr[best_i[i]]][:12]} (v{int(best_k[i])})", fontsize=6)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "near_duplicate_examples.png"), dpi=200)
    print(f"\nSaved near_duplicates_v2.csv, near_duplicates_thresholds.csv, near_duplicate_examples.png in {args.out}")


if __name__ == "__main__":
    main()
