"""
leakage_check.py - near-duplicate check between the TRAIN and TEST partitions (review comment 4).

1. Perceptual (difference) hash: a test image counts as a near-duplicate if its Hamming distance to some
   training image is <= --threshold (64-bit hash; 0-5 is a near-identical image).
2. Optional (--embed): cosine similarity of the trained model's pooled features; a test image is a
   near-duplicate if its most similar training image has similarity >= --embed_threshold. This also finds
   rotated / flipped / colour-shifted copies that the hash misses.
For each trained model it prints accuracy and macro F1 on the full test set and on the test set with the
near-duplicates removed.

    python leakage_check.py --data_dir tomato_dataset --models_dir outputs --embed
"""
import argparse
import csv
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score

from data import list_images, make_dataset, split_data
from models import get_preprocess_fn
from stats_utils import dhash, min_hamming

p = argparse.ArgumentParser()
p.add_argument("--data_dir", required=True)
p.add_argument("--models_dir", default="outputs")
p.add_argument("--models", nargs="+", default=["vgg16", "resnet50"])
p.add_argument("--split_seed", type=int, default=42)
p.add_argument("--threshold", type=int, default=5)
p.add_argument("--embed", action="store_true")
p.add_argument("--embed_threshold", type=float, default=0.98)
p.add_argument("--out", default="analysis_out")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

paths, labels, class_names = list_images(args.data_dir)
C = len(class_names)
(p_tr, y_tr), _, (p_te, y_te) = split_data(paths, labels, seed=args.split_seed)
short = [c.replace("Tomato___", "").replace("_", " ") for c in class_names]

print("Hashing images ...")
h_tr = np.array([dhash(q) for q in p_tr], dtype=np.uint64)
h_te = np.array([dhash(q) for q in p_te], dtype=np.uint64)
d, idx = min_hamming(h_te, h_tr)
dup_hash = d <= args.threshold
print(f"\nHash check: {int(dup_hash.sum())} of {len(p_te)} test images ({dup_hash.mean():.1%}) have a training image "
      f"within Hamming distance {args.threshold}")
print(f"  {'class':28s} {'near-dup':>9s} {'of':>5s}")
for c in range(C):
    m = y_te == c
    print(f"  {short[c]:28s} {int((dup_hash & m).sum()):9d} {int(m.sum()):5d}")
with open(os.path.join(args.out, "near_duplicates_hash.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test_image", "nearest_train_image", "hamming_distance"])
    for i in np.where(dup_hash)[0]:
        w.writerow([p_te[i], p_tr[idx[i]], int(d[i])])


def report(tag, name, y_pred, keep):
    acc_all = (y_pred == y_te).mean()
    acc_keep = (y_pred[keep] == y_te[keep]).mean()
    f1_all = f1_score(y_te, y_pred, average="macro")
    f1_keep = f1_score(y_te[keep], y_pred[keep], labels=list(range(C)), average="macro", zero_division=0)
    print(f"  [{name}] {tag}: all {acc_all:.4f} / macro F1 {f1_all:.4f}  ->  without near-duplicates "
          f"(n={int(keep.sum())}) {acc_keep:.4f} / {f1_keep:.4f}")


for name in args.models:
    model = tf.keras.models.load_model(os.path.join(args.models_dir, name, f"{name}_tomato.keras"))
    pre = get_preprocess_fn(name)
    probs = model.predict(make_dataset(p_te, y_te, pre, 64), verbose=0)
    y_pred = probs.argmax(1)
    print(f"\n{name}")
    report("hash filter", name, y_pred, ~dup_hash)
    if args.embed:
        gap = [l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)][0]
        feat = tf.keras.Model(model.input, gap.output)
        f_tr = feat.predict(make_dataset(p_tr, y_tr, pre, 64), verbose=0)
        f_te = feat.predict(make_dataset(p_te, y_te, pre, 64), verbose=0)
        f_tr /= np.linalg.norm(f_tr, axis=1, keepdims=True) + 1e-9
        f_te /= np.linalg.norm(f_te, axis=1, keepdims=True) + 1e-9
        sim = f_te @ f_tr.T
        mx = sim.max(1)
        dup_emb = mx >= args.embed_threshold
        print(f"  embedding check: {int(dup_emb.sum())} of {len(p_te)} test images ({dup_emb.mean():.1%}) have a "
              f"training image with cosine similarity >= {args.embed_threshold}")
        report("embedding filter", name, y_pred, ~dup_emb)
        report("hash + embedding filter", name, y_pred, ~(dup_emb | dup_hash))
