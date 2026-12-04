"""
sample_test.py - Classify randomly chosen leaf images (equal number per class, taken from the
held-out TEST split) with the trained VGG16 and ResNet50 models.

Run from the Tomato-scan folder (needs data.py, models.py and the outputs/ folder):

    python sample_test.py --data_dir tomato_dataset --per_class 3

Prints one line per image and a summary, and saves sample_test_results.csv.
"""
import argparse
import csv
import json
import os
import random

import numpy as np
import tensorflow as tf

from data import list_images, split_data
from models import get_preprocess_fn

parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", required=True)
parser.add_argument("--outputs", default="outputs")
parser.add_argument("--per_class", type=int, default=3)
parser.add_argument("--seed", type=int, default=7, help="seed for picking the images")
parser.add_argument("--split_seed", type=int, default=42, help="must match the seed used in training")
args = parser.parse_args()

paths, labels, class_names = list_images(args.data_dir)
_, _, (p_test, y_test) = split_data(paths, labels, seed=args.split_seed)  # same split as training

rng = random.Random(args.seed)
picked = []
for c, cname in enumerate(class_names):
    idx = [i for i in range(len(p_test)) if y_test[i] == c]
    for i in rng.sample(idx, args.per_class):
        picked.append((str(p_test[i]), c))
print(f"Selected {len(picked)} test images ({args.per_class} per class)\n")

names = ["vgg16", "resnet50"]
models = {n: tf.keras.models.load_model(f"{args.outputs}/{n}/{n}_tomato.keras") for n in names}
saved_classes = json.load(open(f"{args.outputs}/vgg16/class_names.json"))
assert saved_classes == class_names, "Class order differs from the trained models"


def predict(name, path):
    img = tf.keras.utils.load_img(path, target_size=(224, 224))
    x = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)
    probs = models[name].predict(get_preprocess_fn(name)(x), verbose=0)[0]
    k = int(probs.argmax())
    return k, float(probs[k])


rows, correct = [], {n: 0 for n in names}
per_class = {n: {c: 0 for c in class_names} for n in names}
for path, c in picked:
    row = {"image": os.path.basename(path), "true": class_names[c]}
    line = f"{row['image'][:28]:28s} true={class_names[c].replace('Tomato___', '')[:22]:22s}"
    for n in names:
        k, conf = predict(n, path)
        ok = k == c
        correct[n] += ok
        per_class[n][class_names[c]] += ok
        row[f"{n}_pred"], row[f"{n}_conf"], row[f"{n}_correct"] = class_names[k], round(conf, 4), ok
        line += f" | {n}: {class_names[k].replace('Tomato___', '')[:18]:18s} {conf:6.1%} {'OK' if ok else 'WRONG'}"
    rows.append(row)
    print(line)

print("\nSummary")
for n in names:
    print(f"  {n:9s}: {correct[n]}/{len(picked)} correct ({correct[n] / len(picked):.1%})")
    for cname in class_names:
        print(f"      {cname:50s} {per_class[n][cname]}/{args.per_class}")

with open("sample_test_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nSaved sample_test_results.csv")
