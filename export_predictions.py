"""export_predictions.py - converts predictions_<model>.npz (analysis.py) or test_predictions.npz (train_evaluate.py)
into one CSV with the per-image predictions. No TensorFlow needed.

    python export_predictions.py --npz analysis_out/predictions_vgg16.npz --classes outputs/vgg16/class_names.json --out vgg16_test_predictions.csv
"""
import argparse
import csv
import json

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--npz", required=True)
p.add_argument("--classes", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
z = np.load(a.npz, allow_pickle=True)
cn = json.load(open(a.classes))
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image", "true", "pred", "confidence", "correct"])
    for pth, t, q, pr in zip(z["paths"], z["y_true"], z["y_pred"], z["probs"].max(1)):
        w.writerow([str(pth).replace("\\", "/"), cn[t], cn[q], round(float(pr), 4), bool(t == q)])
print("wrote", a.out)
