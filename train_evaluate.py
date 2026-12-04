"""
train_evaluate.py (v2) - matched-protocol training of VGG16 / ResNet50 with several seeds.

What is new compared with the first version
  * same fine-tuning budget and a comparable unfrozen part for both models (--unfreeze stages)
  * explicit best-epoch checkpoint (the evaluated weights are always the lowest-validation-loss epoch)
  * optional fine-tuning learning-rate search on the validation set (--lr_grid), separately per model
  * several seeds (--seeds), optionally with a different data split per seed (--vary_split)
  * per-image test predictions, metrics.json and parameter counts saved for every run

Examples
  python train_evaluate.py --data_dir tomato_dataset --model both --seeds 1 2 3 4 5
  python train_evaluate.py --data_dir tomato_dataset --model resnet50 --seeds 42 --lr_grid 1e-5 3e-5 1e-4
"""
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from data import get_class_weights, list_images, make_dataset, split_data
from models import build_model, count_params, get_preprocess_fn, unfreeze


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--model", default="both", choices=["vgg16", "resnet50", "both"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--split_seed", type=int, default=42, help="data split seed (ignored with --vary_split)")
    p.add_argument("--vary_split", action="store_true", help="use the run seed for the data split as well")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs_head", type=int, default=8)
    p.add_argument("--epochs_finetune", type=int, default=15)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--lr_grid", type=float, nargs="+", default=[1e-5],
                   help="fine-tuning learning rates to try; the one with the lowest validation loss is kept")
    p.add_argument("--unfreeze", default="stages", help="baseline | stages | N (last N backbone layers)")
    p.add_argument("--no_cache", action="store_true", help="do not cache resized images in RAM")
    p.add_argument("--output_dir", default="outputs_v2")
    return p.parse_args()


def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def callbacks(patience, ckpt):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True, save_weights_only=True),
    ]


def run_one(name, seed, args, paths, labels, class_names):
    tf.keras.utils.set_random_seed(seed)
    split_seed = seed if args.vary_split else args.split_seed
    (p_tr, y_tr), (p_va, y_va), (p_te, y_te) = split_data(paths, labels, seed=split_seed)
    out = os.path.join(args.output_dir, name, f"seed{seed}")
    os.makedirs(out, exist_ok=True)

    pre = get_preprocess_fn(name)
    cache = not args.no_cache
    train_ds = make_dataset(p_tr, y_tr, pre, args.batch_size, training=True, seed=seed, cache=cache)
    val_ds = make_dataset(p_va, y_va, pre, args.batch_size, cache=cache)
    test_ds = make_dataset(p_te, y_te, pre, args.batch_size)  # uncached, not shuffled
    cw = get_class_weights(y_tr)

    model, backbone = build_model(name, len(class_names))
    total, trainable_head = count_params(model)
    t0 = time.time()

    # ---- stage 1: head only ----
    head_ckpt = os.path.join(out, "head.weights.h5")
    compile_model(model, args.lr_head)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head, class_weight=cw,
                   callbacks=callbacks(args.patience, head_ckpt), verbose=2)
    model.load_weights(head_ckpt)  # lowest-validation-loss epoch of stage 1

    # ---- stage 2: fine-tuning, learning rate chosen on the validation set ----
    results, best = [], None
    for lr in args.lr_grid:
        model.load_weights(head_ckpt)
        unfreeze(backbone, name, args.unfreeze)
        _, trainable_ft = count_params(model)
        compile_model(model, lr)
        ckpt = os.path.join(out, f"ft_lr{lr:g}.weights.h5")
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_finetune, class_weight=cw,
                       callbacks=callbacks(args.patience, ckpt), verbose=2)
        best_ep = int(np.argmin(h2.history["val_loss"])) + 1
        rec = {"lr": lr, "best_val_loss": float(min(h2.history["val_loss"])), "best_epoch": best_ep,
               "epochs_run": len(h2.history["val_loss"]),
               "val_acc_at_best": float(h2.history["val_accuracy"][best_ep - 1])}
        results.append(rec)
        if best is None or rec["best_val_loss"] < best["best_val_loss"]:
            best = dict(rec, ckpt=ckpt, history=h2.history)
    model.load_weights(best["ckpt"])  # evaluated weights = best fine-tuning epoch of the chosen learning rate
    train_seconds = time.time() - t0

    # ---- single evaluation on the test set ----
    probs = model.predict(test_ds, verbose=0)
    y_pred = probs.argmax(1)
    acc = float(accuracy_score(y_te, y_pred))
    pm, rm, fm, _ = precision_recall_fscore_support(y_te, y_pred, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(y_te, y_pred, average="weighted", zero_division=0)
    pc, rc, fc, sc = precision_recall_fscore_support(y_te, y_pred, labels=list(range(len(class_names))), zero_division=0)
    cm = confusion_matrix(y_te, y_pred, labels=list(range(len(class_names))))
    metrics = {
        "model": name, "seed": seed, "split_seed": split_seed, "unfreeze": args.unfreeze,
        "accuracy": acc, "macro": [pm, rm, fm], "weighted": [pw, rw, fw],
        "per_class": {c: {"precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i]), "support": int(sc[i]),
                          "fn": int(sc[i] - cm[i, i]), "fp": int(cm[:, i].sum() - cm[i, i])}
                      for i, c in enumerate(class_names)},
        "params_total": total, "params_trainable_head_stage": trainable_head, "params_trainable_finetune_stage": trainable_ft,
        "lr_search": results, "chosen_lr": best["lr"], "best_epoch": best["best_epoch"], "train_seconds": train_seconds,
        "head_epochs_run": len(h1.history["val_loss"]),
    }
    json.dump(metrics, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    np.savez(os.path.join(out, "test_predictions.npz"), y_true=y_te, y_pred=y_pred, probs=probs, paths=p_te)
    np.savetxt(os.path.join(out, "confusion_matrix.csv"), cm, fmt="%d", delimiter=",")
    with open(os.path.join(out, "classification_report.txt"), "w") as f:
        f.write(classification_report(y_te, y_pred, target_names=class_names, digits=4))
    model.save(os.path.join(out, f"{name}_tomato.keras"))
    json.dump(class_names, open(os.path.join(out, "class_names.json"), "w"), indent=2)
    for fn in os.listdir(out):  # remove the temporary checkpoints
        if fn.endswith(".weights.h5"):
            os.remove(os.path.join(out, fn))
    print(f"[{name} seed {seed}] test accuracy {acc:.4f}, macro F1 {fm:.4f}, lr {best['lr']:g}, best epoch {best['best_epoch']}")
    return metrics


def main():
    args = parse_args()
    paths, labels, class_names = list_images(args.data_dir)
    print(f"{len(paths)} images, {len(class_names)} classes")
    names = ["vgg16", "resnet50"] if args.model == "both" else [args.model]
    for seed in args.seeds:
        for name in names:
            run_one(name, seed, args, paths, labels, class_names)


if __name__ == "__main__":
    main()
