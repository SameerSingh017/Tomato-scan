"""
latency.py (v2) - inference time with the SPREAD of the timed calls (Round 5, revision 1).

For every model and batch size it times --runs single calls after --warmup warm-up calls and reports mean, SD, median,
interquartile range, minimum and maximum (ms per image), the number of threads, the available memory and the memory used by
the process (needs `pip install psutil`; skipped if missing). Use the same machine as before, close other programs first, and
run it ONCE per session; for repeated sessions run it several times and compare the printed medians.

    python latency.py --models_dir outputs
"""
import argparse
import json
import os
import platform
import subprocess
import time

import numpy as np
import tensorflow as tf

try:
    import psutil
except ImportError:
    psutil = None

p = argparse.ArgumentParser()
p.add_argument("--models_dir", default="outputs")
p.add_argument("--models", nargs="+", default=["vgg16", "resnet50"])
p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
p.add_argument("--runs", type=int, default=30, help="timed calls per batch size")
p.add_argument("--warmup", type=int, default=5)
p.add_argument("--out", default="analysis_out")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)


def cpu_name():
    try:
        if platform.system() == "Windows":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
            if out:
                return out.splitlines()[0].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def mem():
    if psutil is None:
        return {}
    vm = psutil.virtual_memory()
    return {"available_MB": round(vm.available / 1e6), "total_MB": round(vm.total / 1e6),
            "process_rss_MB": round(psutil.Process().memory_info().rss / 1e6)}


info = {"processor": cpu_name(), "tensorflow": tf.__version__, "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
        "intra_op_threads": tf.config.threading.get_intra_op_parallelism_threads() or "default",
        "inter_op_threads": tf.config.threading.get_inter_op_parallelism_threads() or "default",
        "runs": args.runs, "warmup": args.warmup, "memory_at_start": mem(), "models": {}}
print(info["processor"], "| TF", tf.__version__, "| GPUs:", info["gpus"] or "none", "| memory:", info["memory_at_start"])
for name in args.models:
    path = os.path.join(args.models_dir, name, f"{name}_tomato.keras")
    model = tf.keras.models.load_model(path)
    info["models"][name] = {}
    for bs in args.batches:
        x = tf.random.uniform((bs, 224, 224, 3), 0, 255)
        for _ in range(args.warmup):
            model(x, training=False).numpy()
        t = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            model(x, training=False).numpy()
            t.append((time.perf_counter() - t0) / bs * 1000)   # ms per image
        t = np.array(t)
        q1, med, q3 = np.percentile(t, [25, 50, 75])
        rec = {"mean": round(float(t.mean()), 2), "sd": round(float(t.std(ddof=1)), 2), "median": round(float(med), 2),
               "iqr": [round(float(q1), 2), round(float(q3), 2)], "min": round(float(t.min()), 2), "max": round(float(t.max()), 2),
               "memory_after": mem()}
        info["models"][name][f"batch{bs}"] = rec
        print(f"{name:9s} batch {bs:3d}: mean {rec['mean']:8.2f} ms/img, SD {rec['sd']:7.2f}, median {rec['median']:8.2f} "
              f"[IQR {q1:.2f}-{q3:.2f}], min {rec['min']:.2f}, max {rec['max']:.2f}  {rec['memory_after']}")
    n = int(model.count_params())
    info["models"][name].update({"params": n, "float32_MB": round(n * 4 / 1e6, 1), "file_MB": round(os.path.getsize(path) / 1e6, 1)})
    del model
    tf.keras.backend.clear_session()
json.dump(info, open(os.path.join(args.out, "latency_v2.json"), "w"), indent=2)
print("saved latency_v2.json")
