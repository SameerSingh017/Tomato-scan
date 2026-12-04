"""
latency.py - inference time and size of the saved models on the CURRENT machine (Round-2 review, comment 6).
Prints the processor, TensorFlow version, ms per image at batch size 1 and 32, the float32 weight size
(4 bytes per parameter, the size that matters for deployment) and the saved-file size.
Run it on the CPU used for the analyses and, if available, on the GPU, and report both.

    python latency.py --models_dir outputs
"""
import argparse
import json
import os
import platform
import subprocess
import time

import tensorflow as tf

p = argparse.ArgumentParser()
p.add_argument("--models_dir", default="outputs")
p.add_argument("--models", nargs="+", default=["vgg16", "resnet50"])
p.add_argument("--runs1", type=int, default=100)
p.add_argument("--runs32", type=int, default=20)
p.add_argument("--out", default="analysis_out")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)


def cpu_name():
    try:
        if platform.system() == "Windows":
            out = subprocess.check_output("wmic cpu get name", shell=True, text=True).split("\n")
            return [l.strip() for l in out if l.strip() and l.strip() != "Name"][0]
        if platform.system() == "Linux":
            for l in open("/proc/cpuinfo"):
                if l.startswith("model name"):
                    return l.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


info = {"processor": cpu_name(), "tensorflow": tf.__version__,
        "gpus": [d.name for d in tf.config.list_physical_devices("GPU")], "models": {}}
print(info["processor"], "| TF", tf.__version__, "| GPUs:", info["gpus"] or "none")
x1 = tf.random.uniform((1, 224, 224, 3), 0, 255)
x32 = tf.random.uniform((32, 224, 224, 3), 0, 255)
for name in args.models:
    path = os.path.join(args.models_dir, name, f"{name}_tomato.keras")
    model = tf.keras.models.load_model(path)
    for _ in range(10):
        model(x1, training=False).numpy()
    t0 = time.perf_counter()
    for _ in range(args.runs1):
        model(x1, training=False).numpy()
    l1 = (time.perf_counter() - t0) / args.runs1 * 1000
    for _ in range(3):
        model(x32, training=False).numpy()
    t0 = time.perf_counter()
    for _ in range(args.runs32):
        model(x32, training=False).numpy()
    l32 = (time.perf_counter() - t0) / args.runs32 / 32 * 1000
    n = int(model.count_params())
    info["models"][name] = {"params": n, "float32_MB": round(n * 4 / 1e6, 1), "file_MB": round(os.path.getsize(path) / 1e6, 1),
                            "ms_per_image_batch1": round(l1, 2), "ms_per_image_batch32": round(l32, 2)}
    print(name, info["models"][name])
json.dump(info, open(os.path.join(args.out, "latency.json"), "w"), indent=2)
