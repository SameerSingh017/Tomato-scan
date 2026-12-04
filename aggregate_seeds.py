"""
aggregate_seeds.py - mean +/- standard deviation over the seeds written by train_evaluate.py.

    python aggregate_seeds.py --outputs outputs_v2
"""
import argparse
import glob
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--outputs", default="outputs_v2")
args = p.parse_args()

runs = {}
for f in sorted(glob.glob(os.path.join(args.outputs, "*", "seed*", "metrics.json"))):
    m = json.load(open(f))
    runs.setdefault(m["model"], []).append(m)

ms = lambda v: f"{np.mean(v):.4f} +/- {np.std(v, ddof=1) if len(v) > 1 else 0:.4f}"
print(f"{'model':9s} {'runs':>4s} {'accuracy':>18s} {'macro F1':>18s} {'healthy FN':>11s} {'best epoch':>10s} {'minutes':>8s}")
for name, rs in runs.items():
    hf = [r["per_class"]["Tomato___healthy"]["fn"] for r in rs]
    fp = [sum(v["fp"] for k, v in r["per_class"].items() if k == "Tomato___healthy") for r in rs]
    print(f"{name:9s} {len(rs):4d} {ms([r['accuracy'] for r in rs]):>18s} {ms([r['macro'][2] for r in rs]):>18s} "
          f"{np.mean(hf):11.1f} {np.mean([r['best_epoch'] for r in rs]):10.1f} {np.mean([r['train_seconds'] for r in rs]) / 60:8.1f}")
print("\nChosen fine-tuning learning rate per seed:")
for name, rs in runs.items():
    print(f"  {name:9s}", [r["chosen_lr"] for r in rs])
print("\nDiseased leaves labelled healthy (false positives of the healthy class):")
for name, rs in runs.items():
    print(f"  {name:9s}", [r["per_class"]["Tomato___healthy"]["fp"] for r in rs])
if len(runs) == 2:
    a, b = list(runs)
    common = sorted({r["seed"] for r in runs[a]} & {r["seed"] for r in runs[b]})
    d = [next(r for r in runs[a] if r["seed"] == s)["accuracy"] - next(r for r in runs[b] if r["seed"] == s)["accuracy"] for s in common]
    print(f"\nPaired accuracy difference {a} - {b} per seed: {[round(x * 100, 2) for x in d]} points; "
          f"mean {np.mean(d) * 100:.2f}")
