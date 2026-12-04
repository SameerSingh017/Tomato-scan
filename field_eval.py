"""
field_eval.py - evaluate the trained models on field images with matching tomato classes (review comment 8).

Download PlantDoc (Singh et al., 2020) and point --field_dir at a folder that has one sub-folder per class
(for example its 'test' folder). No retraining is needed. Edit MAPPING if your folder names differ.

    python field_eval.py --field_dir PlantDoc/test --models_dir outputs

Reports, per model: accuracy and macro F1 over the overlapping classes (10-way prediction, and also with the
prediction restricted to the overlapping classes), per-class recall, and saves a confusion matrix CSV.
"""
import argparse
import csv
import json
import os

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score

from data import IMAGE_EXTS, IMG_SIZE
from models import get_preprocess_fn

# field folder name  ->  PlantVillage class folder name (PlantDoc has no 'Target Spot' class)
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

p = argparse.ArgumentParser()
p.add_argument("--field_dir", required=True)
p.add_argument("--models_dir", default="outputs")
p.add_argument("--models", nargs="+", default=["vgg16", "resnet50"])
p.add_argument("--out", default="analysis_out")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

class_names = json.load(open(os.path.join(args.models_dir, args.models[0], "class_names.json")))
cidx = {c: i for i, c in enumerate(class_names)}

paths, y = [], []
for folder, target in MAPPING.items():
    d = os.path.join(args.field_dir, folder)
    if not os.path.isdir(d):
        print("missing folder:", d)
        continue
    for f in sorted(os.listdir(d)):
        if f.lower().endswith(IMAGE_EXTS):
            paths.append(os.path.join(d, f))
            y.append(cidx[target])
y = np.array(y)
present = sorted(set(y.tolist()))
print(f"{len(paths)} field images in {len(present)} overlapping classes")
for c in present:
    print(f"  {class_names[c]:50s} {int((y == c).sum())}")


def load(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(img, IMG_SIZE)


for name in args.models:
    model = tf.keras.models.load_model(os.path.join(args.models_dir, name, f"{name}_tomato.keras"))
    pre = get_preprocess_fn(name)
    ds = tf.data.Dataset.from_tensor_slices(np.array(paths)).map(
        lambda q: pre(tf.cast(load(q), tf.float32)), num_parallel_calls=tf.data.AUTOTUNE).batch(32)
    probs = model.predict(ds, verbose=0)
    pred = probs.argmax(1)
    mask = np.full(probs.shape[1], -np.inf)
    mask[present] = 0
    pred_r = (np.log(probs + 1e-12) + mask).argmax(1)
    print(f"\n[{name}] 10-way prediction : accuracy {(pred == y).mean():.4f}, macro F1 {f1_score(y, pred, labels=present, average='macro', zero_division=0):.4f}")
    print(f"[{name}] restricted to the {len(present)} overlapping classes: accuracy {(pred_r == y).mean():.4f}, "
          f"macro F1 {f1_score(y, pred_r, labels=present, average='macro', zero_division=0):.4f}")
    for c in present:
        m = y == c
        print(f"    recall {class_names[c]:50s} {(pred[m] == c).mean():.3f}  (n={int(m.sum())})")
    cm = np.zeros((len(class_names), len(class_names)), int)
    for t, q in zip(y, pred):
        cm[t, q] += 1
    np.savetxt(os.path.join(args.out, f"field_confusion_{name}.csv"), cm, fmt="%d", delimiter=",")
