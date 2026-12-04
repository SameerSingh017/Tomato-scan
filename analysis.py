"""
analysis.py - post-hoc analysis of the TRAINED models (no retraining needed).

Produces everything the review asks for that can be computed from saved models:
  * per-image test predictions (so that paired tests are possible)
  * confusion matrices (counts and row-normalised) and exact per-class FN / FP counts
  * exact McNemar test and paired bootstrap CIs (accuracy and macro-F1 difference, VGG16 vs ResNet50)
  * parameter counts (total, trainable per fine-tuning scheme), saved-model size
  * inference time (batch size 1 and 32) on the current device
  * software versions

Run it on the baseline models (use the same --split_seed as in training, 42):
    python analysis.py --data_dir tomato_dataset --models_dir outputs
The baseline numbers (VGG16 2,625/2,724 correct, ResNet50 2,550/2,724) are printed as a check.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score

from data import list_images, make_dataset, split_data
from models import build_model, count_params, get_preprocess_fn, unfreeze
from stats_utils import mcnemar_exact, paired_bootstrap

p = argparse.ArgumentParser()
p.add_argument("--data_dir", required=True)
p.add_argument("--models_dir", default="outputs", help="folder containing <model>/<model>_tomato.keras")
p.add_argument("--models", nargs="+", default=["vgg16", "resnet50"])
p.add_argument("--split_seed", type=int, default=42)
p.add_argument("--boot", type=int, default=2000)
p.add_argument("--batch_size", type=int, default=16, help="lower this if the process dies without an error (memory)")
p.add_argument("--skip_latency", action="store_true")
p.add_argument("--out", default="analysis_out")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

paths, labels, class_names = list_images(args.data_dir)
C = len(class_names)
_, (p_va, y_va), (p_te, y_te) = split_data(paths, labels, seed=args.split_seed)
short = [c.replace("Tomato___", "").replace("_", " ")[:24] for c in class_names]
summary = {"versions": {"tensorflow": tf.__version__, "keras": getattr(tf.keras, "__version__", "?"),
                        "scikit-learn": sklearn.__version__, "numpy": np.__version__},
           "device": [d.name for d in tf.config.list_physical_devices("GPU")] or ["CPU"]}
print("Versions:", summary["versions"], "| devices:", summary["device"])

preds = {}
for name in args.models:
    path = os.path.join(args.models_dir, name, f"{name}_tomato.keras")
    model = tf.keras.models.load_model(path)
    print(f'\n[{name}] loaded {path}', flush=True)
    ds = make_dataset(p_te, y_te, get_preprocess_fn(name), batch_size=args.batch_size, cache=False)
    print(f'[{name}] predicting on {len(y_te)} test images ...', flush=True)
    probs = model.predict(ds, verbose=1)
    y_pred = probs.argmax(1)
    preds[name] = y_pred
    # validation accuracy / loss of the saved model: identifies WHICH epoch was saved in the baseline run
    # (training logs: VGG16 epoch 7 = 0.9629 / 0.1195, epoch 10 = 0.9585 / 0.1460; ResNet50 best epoch 1 = 0.9343 / 0.1994)
    print(f'[{name}] predicting on {len(y_va)} validation images ...', flush=True)
    pv = model.predict(make_dataset(p_va, y_va, get_preprocess_fn(name), batch_size=args.batch_size, cache=False), verbose=1)
    val_acc = float((pv.argmax(1) == y_va).mean())
    val_loss = float(-np.log(pv[np.arange(len(y_va)), y_va] + 1e-12).mean())
    print(f"\n[{name}] saved model: validation accuracy {val_acc:.4f}, validation loss {val_loss:.4f}")
    correct = int((y_pred == y_te).sum())
    cm = confusion_matrix(y_te, y_pred, labels=list(range(C)))
    fn = cm.sum(1) - np.diag(cm)
    fp = cm.sum(0) - np.diag(cm)
    print(f"\n[{name}] correct {correct}/{len(y_te)} = {correct / len(y_te):.4f}, "
          f"macro F1 {f1_score(y_te, y_pred, average='macro'):.4f}")
    print(f"  {'class':26s} {'n':>4s} {'FN(missed)':>11s} {'FP(false alarms)':>17s}")
    for i in range(C):
        print(f"  {short[i]:26s} {int(cm[i].sum()):4d} {int(fn[i]):11d} {int(fp[i]):17d}")
    # biggest off-diagonal cells (source -> predicted class)
    off = [(cm[i, j], i, j) for i in range(C) for j in range(C) if i != j and cm[i, j] > 0]
    off.sort(reverse=True)
    print("  largest confusions (true -> predicted : count):")
    top = [f"{short[i]} -> {short[j]}: {int(n)}" for n, i, j in off[:8]]
    for t in top:
        print("   ", t)

    np.savez(os.path.join(args.out, f"predictions_{name}.npz"), y_true=y_te, y_pred=y_pred, probs=probs, paths=p_te)
    np.savetxt(os.path.join(args.out, f"confusion_{name}.csv"), cm, fmt="%d", delimiter=",")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, mat, ttl, fmt in [(axes[0], cm, "counts", "d"), (axes[1], cm / cm.sum(1, keepdims=True), "row-normalised", ".2f")]:
        im = ax.imshow(mat, cmap="Blues")
        ax.set_xticks(range(C)); ax.set_yticks(range(C))
        ax.set_xticklabels(short, rotation=60, ha="right", fontsize=7); ax.set_yticklabels(short, fontsize=7)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{name}: confusion matrix ({ttl})")
        thr = mat.max() / 2
        for i in range(C):
            for j in range(C):
                v = mat[i, j]
                if v > 0:
                    ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=6,
                            color="white" if v > thr else "black")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, f"confusion_{name}.png"), dpi=200); plt.close(fig)

    # size and parameters
    summary[name] = {
        "correct": correct, "accuracy": correct / len(y_te), "val_accuracy": val_acc, "val_loss": val_loss,
        "params_total": int(model.count_params()),
        "file_size_mb": round(os.path.getsize(path) / 1e6, 1),
        "fn": {short[i]: int(fn[i]) for i in range(C)}, "fp": {short[i]: int(fp[i]) for i in range(C)},
        "largest_confusions": top,
    }
    # latency
    if args.skip_latency:
        lat1 = lat32 = float("nan")
    else:
        x1 = tf.random.uniform((1, 224, 224, 3), 0, 255)
        x32 = tf.random.uniform((32, 224, 224, 3), 0, 255)
        for _ in range(10):
            model(x1, training=False).numpy()
        t0 = time.time()
        for _ in range(100):
            model(x1, training=False).numpy()
        lat1 = (time.time() - t0) / 100 * 1000
        for _ in range(3):
            model(x32, training=False).numpy()
        t0 = time.time()
        for _ in range(20):
            model(x32, training=False).numpy()
        lat32 = (time.time() - t0) / 20 / 32 * 1000
    summary[name].update({"latency_ms_batch1": round(lat1, 2), "latency_ms_per_image_batch32": round(lat32, 2)})
    print(f"  size {summary[name]['file_size_mb']} MB, params {summary[name]['params_total']:,}, "
          f"latency {lat1:.1f} ms/image (batch 1), {lat32:.2f} ms/image (batch 32)")

    # trainable parameters per fine-tuning scheme (fresh model, random weights: only the counts matter)
    m, b = build_model(name, C, weights=None)
    t_head = count_params(m)[1]
    counts = {"head_only": t_head}
    for scheme in ["baseline", "stages"]:
        unfreeze(b, name, scheme)
        counts[f"finetune_{scheme}"] = count_params(m)[1]
    summary[name]["trainable_params"] = counts
    print("  trainable parameters:", {k: f"{v:,}" for k, v in counts.items()})

# paired comparison
if len(args.models) == 2:
    a, b = args.models
    ca, cb = preds[a] == y_te, preds[b] == y_te
    nb, nc, pval = mcnemar_exact(ca, cb)
    boot = paired_bootstrap(y_te, preds[a], preds[b], C, n_boot=args.boot)
    print(f"\nMcNemar (exact): only {a} correct = {nb}, only {b} correct = {nc}, p = {pval:.3g}")
    print(f"Paired bootstrap ({args.boot} resamples), {a} minus {b}: "
          f"accuracy {boot['acc_diff'] * 100:+.2f} points (95% CI {boot['acc_ci'][0] * 100:+.2f} to {boot['acc_ci'][1] * 100:+.2f}), "
          f"macro F1 {boot['f1_diff']:+.4f} (95% CI {boot['f1_ci'][0]:+.4f} to {boot['f1_ci'][1]:+.4f})")
    summary["paired"] = {"only_first_correct": nb, "only_second_correct": nc, "mcnemar_p": pval, **boot}

json.dump(summary, open(os.path.join(args.out, "analysis_summary.json"), "w"), indent=2)
print(f"\nSaved {args.out}/analysis_summary.json, predictions_*.npz, confusion_*.png/csv")
