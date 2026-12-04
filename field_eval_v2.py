"""
field_eval_v2.py - field evaluation on PlantDoc, enlarged (Round-2 review, comment 2).

Differences to field_eval.py
  * --field_dir takes SEVERAL folders (e.g. PlantDoc/train and PlantDoc/test): neither model was trained or tuned on
    PlantDoc, so both folders are valid test data
  * writes the list of files used (field_files.csv) so the set can be reproduced
  * per-image predictions, Wilson 95% intervals, majority-class rate, share of predictions that are blight, number of
    diseased images called healthy and of healthy images called diseased, exact McNemar test between the two models
  * confusion matrices (CSV and PNG) and the class mapping (plantdoc_class_mapping.csv)
  * optional --crop_csv: evaluate leaf crops from the PlantDoc bounding boxes instead of whole images
    (the annotation CSV needs the columns filename, class, xmin, ymin, xmax, ymax; check the column names of your copy)

    python field_eval_v2.py --field_dir PlantDoc/train PlantDoc/test --models_dir outputs
    python field_eval_v2.py --field_dir PlantDoc/train PlantDoc/test --models_dir outputs --crop_csv PlantDoc/train_labels.csv --tag crops
"""
import argparse
import csv
import json
import math
import os

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import f1_score

from models import get_preprocess_fn
from stats_utils import mcnemar_exact

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
IMG_SIZE = (224, 224)
MAPPING = {
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato leaf": "Tomato___healthy",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


p = argparse.ArgumentParser()
p.add_argument("--field_dir", nargs="+", required=True)
p.add_argument("--models_dir", default="outputs")
p.add_argument("--models", nargs="+", default=["vgg16", "resnet50"])
p.add_argument("--crop_csv", default=None)
p.add_argument("--tag", default="whole")
p.add_argument("--batch", type=int, default=32)
p.add_argument("--out", default="analysis_out")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

class_names = json.load(open(os.path.join(args.models_dir, args.models[0], "class_names.json")))
cidx = {c: i for i, c in enumerate(class_names)}
with open(os.path.join(args.out, "plantdoc_class_mapping.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["plantdoc_folder", "plantvillage_class"])
    w.writerows(MAPPING.items())

# ---- collect samples: (path, split, box or None, true class index)
files = {}
for fd in args.field_dir:
    split = os.path.basename(os.path.normpath(fd))
    for folder in MAPPING:
        d = os.path.join(fd, folder)
        if not os.path.isdir(d):
            print("missing folder:", d)
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith(IMAGE_EXTS):
                files[(split, fn)] = (os.path.join(d, fn), folder)
samples = []
if args.crop_csv is None:
    for (split, fn), (path, folder) in files.items():
        samples.append((path, split, None, cidx[MAPPING[folder]]))
else:
    import pandas as pd
    df = pd.read_csv(args.crop_csv)
    df.columns = [c.strip().lower() for c in df.columns]
    by_name = {}
    for (split, fn), (path, folder) in files.items():
        by_name.setdefault(fn, []).append((path, split))
    for _, r in df.iterrows():
        if r["class"] not in MAPPING or r["filename"] not in by_name:
            continue
        for path, split in by_name[r["filename"]]:
            samples.append((path, split, (int(r["xmin"]), int(r["ymin"]), int(r["xmax"]), int(r["ymax"])), cidx[MAPPING[r["class"]]]))
y = np.array([s[3] for s in samples])
present = sorted(set(y.tolist()))
print(f"{len(samples)} field samples ({args.tag}) in {len(present)} overlapping classes")
for c in present:
    print(f"  {class_names[c]:50s} {int((y == c).sum())}")
with open(os.path.join(args.out, f"field_files_{args.tag}.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "split", "box_xmin_ymin_xmax_ymax", "true_class"])
    for s in samples:
        w.writerow([s[0], s[1], "" if s[2] is None else " ".join(map(str, s[2])), class_names[s[3]]])


def load(sample):
    path, _, box, _ = sample
    im = Image.open(path).convert("RGB")
    if box is not None:
        im = im.crop(box)
    return tf.image.resize(np.asarray(im, dtype=np.float32), IMG_SIZE).numpy()


healthy = cidx["Tomato___healthy"]
blight = {cidx["Tomato___Early_blight"], cidx["Tomato___Late_blight"]}
preds = {}
for name in args.models:
    model = tf.keras.models.load_model(os.path.join(args.models_dir, name, f"{name}_tomato.keras"))
    pre = get_preprocess_fn(name)
    probs = []
    for s in range(0, len(samples), args.batch):
        x = np.stack([load(q) for q in samples[s:s + args.batch]])
        probs.append(model.predict(pre(x), verbose=0))
    probs = np.concatenate(probs)
    pred = probs.argmax(1)
    preds[name] = pred
    k = int((pred == y).sum())
    lo, hi = wilson(k, len(y))
    maj = max(int((y == c).sum()) for c in present) / len(y)
    print(f"\n[{name}] accuracy {k / len(y):.4f} ({k}/{len(y)}; 95% Wilson {lo:.3f} to {hi:.3f}); majority-class rate {maj:.3f}")
    print(f"[{name}] macro F1 over the {len(present)} classes present: "
          f"{f1_score(y, pred, labels=present, average='macro', zero_division=0):.4f}")
    print(f"[{name}] predictions that are early or late blight: {int(np.isin(pred, list(blight)).sum())}/{len(y)}")
    print(f"[{name}] diseased images called healthy: {int(((y != healthy) & (pred == healthy)).sum())}; "
          f"healthy images called diseased: {int(((y == healthy) & (pred != healthy)).sum())}")
    for c in present:
        m = y == c
        lo, hi = wilson(int((pred[m] == c).sum()), int(m.sum()))
        print(f"    recall {class_names[c]:50s} {(pred[m] == c).mean():.3f}  (n={int(m.sum())}, 95% {lo:.2f}-{hi:.2f})")
    with open(os.path.join(args.out, f"field_predictions_{name}_{args.tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "true", "pred", "confidence", "correct"])
        for s, q, pr in zip(samples, pred, probs.max(1)):
            w.writerow([s[0], s[1], class_names[s[3]], class_names[q], round(float(pr), 4), bool(q == s[3])])
    cm = np.zeros((len(class_names), len(class_names)), int)
    for t_, q in zip(y, pred):
        cm[t_, q] += 1
    np.savetxt(os.path.join(args.out, f"field_confusion_{name}_{args.tag}.csv"), cm, fmt="%d", delimiter=",")

if len(args.models) == 2:
    a, b = args.models
    nb, nc, pv = mcnemar_exact(preds[a] == y, preds[b] == y)
    print(f"\nMcNemar (exact): only {a} correct = {nb}, only {b} correct = {nc}, p = {pv:.3g}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

short = [c.replace("Tomato___", "").replace("_", " ")[:16] for c in class_names]
fig, axes = plt.subplots(1, len(args.models), figsize=(3.7 * len(args.models), 3.6), squeeze=False)
for ax, name in zip(axes[0], args.models):
    cm = np.loadtxt(os.path.join(args.out, f"field_confusion_{name}_{args.tag}.csv"), delimiter=",", dtype=int)[present]
    ax.imshow(cm, cmap="Oranges")
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(short, rotation=55, ha="right", fontsize=6)
    ax.set_yticks(range(len(present)))
    ax.set_yticklabels([short[i] for i in present], fontsize=6)
    ax.set_title(f"{name} ({args.tag})", fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6)
plt.tight_layout()
plt.savefig(os.path.join(args.out, f"field_confusion_{args.tag}.png"), dpi=250)
print("saved field_files / field_predictions / field_confusion files in", args.out)
