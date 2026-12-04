"""stats_utils.py - paired statistics and near-duplicate helpers (numpy / scikit-learn / Pillow only)."""
import math

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score


def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired correctness vectors. Returns (b, c, p).
    b = images only model A got right, c = images only model B got right."""
    correct_a, correct_b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b, c, min(1.0, p)


def paired_bootstrap(y_true, pred_a, pred_b, n_classes, n_boot=2000, seed=0):
    """Paired bootstrap over test images: 95% CI of (A - B) for accuracy and macro F1."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    labels = list(range(n_classes))
    d_acc, d_f1 = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, a, b = y_true[idx], pred_a[idx], pred_b[idx]
        d_acc.append((a == yt).mean() - (b == yt).mean())
        d_f1.append(f1_score(yt, a, labels=labels, average="macro", zero_division=0)
                    - f1_score(yt, b, labels=labels, average="macro", zero_division=0))
    q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    return {"acc_diff": float((pred_a == y_true).mean() - (pred_b == y_true).mean()), "acc_ci": q(d_acc),
            "f1_diff": float(f1_score(y_true, pred_a, labels=labels, average="macro", zero_division=0)
                             - f1_score(y_true, pred_b, labels=labels, average="macro", zero_division=0)),
            "f1_ci": q(d_f1)}


def dhash(path, size=8):
    """64-bit difference hash (as uint64) of an image."""
    img = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.uint64(int("".join("1" if b else "0" for b in bits), 2))


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def min_hamming(query_hashes, ref_hashes, chunk=256):
    """For every query hash, the smallest Hamming distance to any reference hash (and its index)."""
    q = np.asarray(query_hashes, dtype=np.uint64)
    r = np.asarray(ref_hashes, dtype=np.uint64)
    best_d = np.empty(len(q), dtype=np.int32)
    best_i = np.empty(len(q), dtype=np.int64)
    for s in range(0, len(q), chunk):
        x = np.bitwise_xor(q[s:s + chunk, None], r[None, :])            # (chunk, n_ref) uint64
        d = _POP[x.view(np.uint8).reshape(x.shape + (8,))].sum(-1)      # popcount
        best_i[s:s + chunk] = d.argmin(1)
        best_d[s:s + chunk] = d.min(1)
    return best_d, best_i
