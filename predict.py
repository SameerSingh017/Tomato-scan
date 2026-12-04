import argparse
import json

import numpy as np
import tensorflow as tf

from models import get_preprocess_fn

parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True)
parser.add_argument("--model", default="resnet50", choices=["vgg16", "resnet50"])
args = parser.parse_args()

model = tf.keras.models.load_model(f"outputs/{args.model}/{args.model}_tomato.keras")
class_names = json.load(open(f"outputs/{args.model}/class_names.json"))

img = tf.keras.utils.load_img(args.image, target_size=(224, 224))
x = np.expand_dims(tf.keras.utils.img_to_array(img), axis=0)
x = get_preprocess_fn(args.model)(x)

probs = model.predict(x, verbose=0)[0]
for i in probs.argsort()[::-1][:3]:
    print(f"{class_names[i]:50s} {probs[i]:.1%}")