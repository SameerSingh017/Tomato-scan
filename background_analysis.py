"""
background_analysis.py - do the saved models rely on the PlantVillage background? (Round-2 review, comment 3)

Needs the SEGMENTED version of PlantVillage (the same images with the background removed; the repository
spMohanty/PlantVillage-Dataset keeps them in raw/segmented, file names end in _final_masked). Pass the folder of
the tomato classes as --seg_dir. Matching is by file name (without extension and without "_final_masked").

  (a) accuracy of each model on the test images in three conditions: original colour image; the segmented image
      (black background); the original leaf on a uniform grey background (leaf mask from the segmented image).
      A drop under the second and third condition means the model uses the background.
  (b) for every test image (or --max_per_class per class): the share of the Grad-CAM mass that lies outside the leaf,
      compared between correct and wrong predictions (Mann-Whitney U test), per model and per class.
      The share is also divided by the share of the image that is background (enrichment; 1 = no preference).

    python background_analysis.py --data_dir tomato_dataset --seg_dir PlantVillage-Dataset/raw/segmented --models_dir outputs
NOT yet run on the authors' data: check the match count it prints first.
"""
import argparse
import csv
import json
import os

import numpy as np
import tensorflow as tf
from PIL import Image
from scipy.stats import mannwhitneyu

from data import IMG_SIZE, list_images, split_data
from models import get_preprocess_fn

p = argparse.ArgumentParser()
p.add_argument("--data_dir", required=True)
p.add_argument("--seg_dir", required=True)
p.add_argument("--models_dir", default="outputs")
p.add_argument("--models", nargs="+", default=["vgg16", "resnet50"])
p.add_argument("--split_seed", type=int, default=42)
p.add_argument("--thr", type=int, default=10, help="grey level above which a pixel of the segmented image is leaf")
p.add_argument("--grey", type=int, default=124, help="grey level of the replaced background")
p.add_argument("--max_per_class", type=int, default=100, help="Grad-CAM images per class (0 = all)")
p.add_argument("--out", default="analysis_out")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)


def stem(fn):
    s = os.path.splitext(fn)[0].lower()
    return s.replace("_final_masked", "")


seg_index = {}
for root, _, files in os.walk(args.seg_dir):
    for fn in files:
        if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            seg_index[stem(fn)] = os.path.join(root, fn)
paths, labels, class_names = list_images(args.data_dir)
_, _, (p_te, y_te) = split_data(paths, labels, seed=args.split_seed)
match = [seg_index.get(stem(os.path.basename(q))) for q in p_te]
have = np.array([m is not None for m in match])
print(f"{int(have.sum())} of {len(p_te)} test images have a segmented counterpart")
if have.sum() == 0:
    raise SystemExit("no matches: check --seg_dir and the file-name pattern in stem()")
idx = np.where(have)[0]


def load(path):
    im = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(im, IMG_SIZE).numpy()


color = np.stack([load(p_te[i]) for i in idx])
seg = np.stack([load(match[i]) for i in idx])
mask = (seg.mean(-1) > args.thr).astype(np.float32)            # (N, 224, 224), 1 = leaf
grey = color * mask[..., None] + args.grey * (1 - mask[..., None])
y = y_te[idx]
bg_frac = 1 - mask.mean((1, 2))
print(f"mean background share of the image: {bg_frac.mean():.3f}")
conds = {"original": color, "segmented (black background)": seg, f"leaf on grey {args.grey}": grey}
summary, rows = {}, []
for name in args.models:
    model = tf.keras.models.load_model(os.path.join(args.models_dir, name, f"{name}_tomato.keras"))
    pre = get_preprocess_fn(name)
    summary[name] = {}
    for cname, arr in conds.items():
        pred = model.predict(pre(arr.copy()), batch_size=16, verbose=0).argmax(1)
        summary[name][cname] = float((pred == y).mean())
        print(f"[{name}] accuracy, {cname}: {summary[name][cname]:.4f} (n={len(y)})")
        if cname == "original":
            pred_orig = pred
    # ---- Grad-CAM mass outside the leaf
    backbone = model.get_layer(name)
    head = model.layers[model.layers.index(backbone) + 1:]

    def cam_of(x, c):
        x = tf.convert_to_tensor(x[None])
        with tf.GradientTape() as tape:
            conv = backbone(pre(x), training=False)
            tape.watch(conv)
            z = conv
            for layer in head:
                z = layer(z, training=False)
            score = z[:, c]
        g = tape.gradient(score, conv)
        w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(w * conv, axis=-1))[0]
        cam = cam / (tf.reduce_max(cam) + 1e-9)
        return tf.image.resize(cam[..., None], IMG_SIZE).numpy()[..., 0]

    rng = np.random.default_rng(0)
    sel = []
    for c in range(len(class_names)):
        ii = np.where(y == c)[0]
        if args.max_per_class and len(ii) > args.max_per_class:
            ii = rng.choice(ii, args.max_per_class, replace=False)
        sel += list(ii)
    for k in sel:
        cam = cam_of(color[k], int(pred_orig[k]))
        tot = float(cam.sum())
        off = float((cam * (1 - mask[k])).sum() / tot) if tot > 0 else float("nan")
        rows.append([name, os.path.basename(p_te[idx[k]]), class_names[y[k]], class_names[pred_orig[k]],
                     bool(pred_orig[k] == y[k]), round(off, 4), round(float(bg_frac[k]), 4),
                     round(off / bg_frac[k], 3) if bg_frac[k] > 0.01 else float("nan")])
with open(os.path.join(args.out, "gradcam_offleaf.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "image", "true", "pred", "correct", "offleaf_share", "background_fraction", "enrichment"])
    w.writerows(rows)
json.dump(summary, open(os.path.join(args.out, "background_accuracy.json"), "w"), indent=2)

print("\nShare of Grad-CAM mass outside the leaf (median [IQR]); Mann-Whitney U, correct vs wrong")
for name in args.models:
    r = [x for x in rows if x[0] == name and not np.isnan(x[5])]
    ok = np.array([x[5] for x in r if x[4]])
    bad = np.array([x[5] for x in r if not x[4]])
    if len(bad) > 0:
        pv = mannwhitneyu(ok, bad).pvalue
        print(f"  {name}: correct {np.median(ok):.3f} [{np.percentile(ok, 25):.3f}-{np.percentile(ok, 75):.3f}] (n={len(ok)}), "
              f"wrong {np.median(bad):.3f} [{np.percentile(bad, 25):.3f}-{np.percentile(bad, 75):.3f}] (n={len(bad)}), p = {pv:.3g}")
    else:
        print(f"  {name}: no wrong predictions in the sample")
print("saved gradcam_offleaf.csv and background_accuracy.json in", args.out)
