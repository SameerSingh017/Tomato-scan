"""
data.py (v2) - dataset listing, stratified split, class weights and tf.data pipelines.

Pipeline order (identical to the baseline run):
    read -> decode (RGB) -> resize to 224x224 (bilinear, no crop) -> [training only] augmentation
    (flip, rotation, zoom, contrast, applied on 0-255 pixel values) -> model-specific preprocess_input
"""
import os

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = (224, 224)
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
AUTOTUNE = tf.data.AUTOTUNE


def list_images(data_dir):
    class_names = sorted(d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)))
    if not class_names:
        raise FileNotFoundError(f"No class folders found in '{data_dir}'")
    paths, labels = [], []
    for idx, cls in enumerate(class_names):
        folder = os.path.join(data_dir, cls)
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(IMAGE_EXTS):
                paths.append(os.path.join(folder, fname))
                labels.append(idx)
    return np.array(paths), np.array(labels), class_names


def split_data(paths, labels, val_size=0.15, test_size=0.15, seed=42):
    """Stratified 70/15/15 split (same call as the baseline run when seed=42)."""
    p_train, p_tmp, y_train, y_tmp = train_test_split(
        paths, labels, test_size=val_size + test_size, stratify=labels, random_state=seed)
    rel_test = test_size / (val_size + test_size)
    p_val, p_test, y_val, y_test = train_test_split(
        p_tmp, y_tmp, test_size=rel_test, stratify=y_tmp, random_state=seed)
    return (p_train, y_train), (p_val, y_val), (p_test, y_test)


def get_class_weights(labels):
    """w_c = N / (C * n_c), computed on the training labels only."""
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def _build_augmenter():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.1),
    ], name="augmentation")


def make_dataset(paths, labels, preprocess_fn, batch_size=32, training=False, seed=42, cache=False):
    """
    cache=False reproduces the baseline pipeline exactly (use it when re-evaluating the baseline models).
    cache=True keeps the resized images (uint8) in RAM after the first epoch: about 1.9 GB for the
    12,712 training images, and much faster epochs. Pixel values are rounded to integers in that case.
    """
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training and not cache:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    def _load(path, label):
        img = tf.io.read_file(path)
        img = tf.io.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)  # float32, 0-255
        if cache:
            img = tf.cast(tf.round(img), tf.uint8)
        return img, label

    ds = ds.map(_load, num_parallel_calls=AUTOTUNE)
    if cache:
        ds = ds.cache()
        if training:
            ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)

    augmenter = _build_augmenter() if training else None

    def _prep(img, label):
        img = tf.cast(img, tf.float32)
        if augmenter is not None:
            img = augmenter(img, training=True)
        return preprocess_fn(img), label

    ds = ds.map(_prep, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)
