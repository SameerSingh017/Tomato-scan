import numpy as np, tensorflow as tf, os
from models import build_model
os.makedirs("release_models", exist_ok=True)
x = np.random.default_rng(0).uniform(0,255,(4,224,224,3)).astype("float32")
for n in ["vgg16","resnet50"]:
    m = tf.keras.models.load_model(f"outputs/{n}/{n}_tomato.keras")
    out = f"release_models/{n}_tomato.weights.h5"
    m.save_weights(out)
    m2,_ = build_model(n,10,weights=None); m2.load_weights(out)
    print(n, "size MB", round(os.path.getsize(out)/1e6,1), "max abs diff", float(np.abs(m.predict(x,verbose=0)-m2.predict(x,verbose=0)).max()))
