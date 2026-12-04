"""
gradcam.py - Grad-CAM heat maps for correct and wrong predictions of chosen classes (review comment 6).

    python gradcam.py --data_dir tomato_dataset --models_dir outputs --model vgg16 \
        --classes "Early_blight" "Target_Spot" "healthy" --n 3

Saves gradcam_<model>.png: for each chosen class, n correctly and n wrongly classified test images
(original on top, Grad-CAM overlay below, titles show true -> predicted class and confidence).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from data import IMG_SIZE, list_images, make_dataset, split_data
from models import get_preprocess_fn

p = argparse.ArgumentParser()
p.add_argument("--data_dir", required=True)
p.add_argument("--models_dir", default="outputs")
p.add_argument("--model", default="vgg16", choices=["vgg16", "resnet50"])
p.add_argument("--classes", nargs="+", default=["Early_blight", "Target_Spot", "healthy"],
               help="substrings of the class folder names")
p.add_argument("--n", type=int, default=3)
p.add_argument("--split_seed", type=int, default=42)
p.add_argument("--out", default="analysis_out")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

paths, labels, class_names = list_images(args.data_dir)
_, _, (p_te, y_te) = split_data(paths, labels, seed=args.split_seed)
name = args.model
model = tf.keras.models.load_model(os.path.join(args.models_dir, name, f"{name}_tomato.keras"))
backbone = model.get_layer(name)
head = model.layers[model.layers.index(backbone) + 1:]  # GAP, Dense, Dropout, Dense
pre = get_preprocess_fn(name)

probs = model.predict(make_dataset(p_te, y_te, pre, 64), verbose=0)
y_pred = probs.argmax(1)


def load_rgb(path):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(img, IMG_SIZE).numpy()


def gradcam(x, class_idx):
    x = tf.convert_to_tensor(x[None])
    with tf.GradientTape() as tape:
        conv = backbone(pre(x), training=False)
        tape.watch(conv)
        y = conv
        for layer in head:
            y = layer(y, training=False)
        score = y[:, class_idx]
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * conv, axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-9)
    return tf.image.resize(cam[..., None], IMG_SIZE).numpy()[..., 0]


rng = np.random.default_rng(0)
rows = []
for sub in args.classes:
    cls = [i for i, c in enumerate(class_names) if sub.lower() in c.lower()]
    if not cls:
        print("no class matches", sub)
        continue
    c = cls[0]
    ok = np.where((y_te == c) & (y_pred == c))[0]
    bad = np.where((y_te == c) & (y_pred != c))[0]
    for tag, pool in [("correct", ok), ("wrong", bad)]:
        take = rng.choice(pool, size=min(args.n, len(pool)), replace=False) if len(pool) else []
        rows += [(i, tag) for i in take]

if rows:
    fig, axes = plt.subplots(2, len(rows), figsize=(2.2 * len(rows), 5.2))
    axes = np.atleast_2d(axes).reshape(2, -1)
    for k, (i, tag) in enumerate(rows):
        img = load_rgb(p_te[i])
        cam = gradcam(img, int(y_pred[i]))
        t = f"{class_names[y_te[i]].replace('Tomato___', '')[:14]}\n-> {class_names[y_pred[i]].replace('Tomato___', '')[:14]} {probs[i].max():.0%}"
        axes[0, k].imshow(img.astype("uint8")); axes[0, k].set_title(t, fontsize=6, color="green" if tag == "correct" else "red")
        axes[1, k].imshow(img.astype("uint8")); axes[1, k].imshow(cam, cmap="jet", alpha=0.45)
        for r in (0, 1):
            axes[r, k].axis("off")
    plt.tight_layout()
    out = os.path.join(args.out, f"gradcam_{name}.png")
    plt.savefig(out, dpi=200)
    print("saved", out)
