"""
models.py (v2) - VGG16 / ResNet50 transfer-learning classifiers with an identical head.

Unfreezing schemes for the fine-tuning stage:
    baseline : VGG16 last 4 layers (all of block 5), ResNet50 last 30 layers   (the first run)
    stages   : VGG16 blocks 4-5,                     ResNet50 stages conv4-conv5 (matched, 'last two stages')
    <int>    : the last N backbone layers
BatchNorm layers always stay frozen.
"""
import numpy as np
from tensorflow.keras import Model, applications, layers

IMG_SHAPE = (224, 224, 3)

MODEL_REGISTRY = {
    "vgg16": {"backbone": applications.VGG16, "preprocess": applications.vgg16.preprocess_input,
              "baseline_layers": 4, "stage_prefixes": ("block4_", "block5_")},
    "resnet50": {"backbone": applications.ResNet50, "preprocess": applications.resnet50.preprocess_input,
                 "baseline_layers": 30, "stage_prefixes": ("conv4_", "conv5_")},
}


def get_preprocess_fn(name):
    return MODEL_REGISTRY[name]["preprocess"]


def build_model(name, num_classes, dropout=0.4, weights="imagenet"):
    """Return (model, backbone) with the backbone frozen. weights=None gives random init (parameter counts only)."""
    backbone = MODEL_REGISTRY[name]["backbone"](include_top=False, weights=weights, input_shape=IMG_SHAPE)
    backbone.trainable = False
    inputs = layers.Input(shape=IMG_SHAPE)
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return Model(inputs, outputs, name=f"{name}_tomato"), backbone


def unfreeze(backbone, name, scheme="baseline"):
    """Unfreeze part of the backbone (BatchNorm stays frozen). Caller must re-compile."""
    backbone.trainable = True
    scheme = str(scheme)
    if scheme == "baseline":
        n = MODEL_REGISTRY[name]["baseline_layers"]
        selected = set(id(l) for l in backbone.layers[-n:])
    elif scheme == "stages":
        pre = MODEL_REGISTRY[name]["stage_prefixes"]
        selected = set(id(l) for l in backbone.layers if l.name.startswith(pre))
    else:
        selected = set(id(l) for l in backbone.layers[-int(scheme):])
    for layer in backbone.layers:
        layer.trainable = id(layer) in selected and not isinstance(layer, layers.BatchNormalization)


def count_params(model):
    total = int(model.count_params())
    trainable = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
    return total, trainable
