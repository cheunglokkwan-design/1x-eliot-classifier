"""Classify your own pictures with the trained model.

    python predict.py photo1.jpg photo2.png
    python predict.py https://example.com/some_sea_creature.jpg
    python predict.py photo.jpg --explain      # also saves a Grad-CAM heatmap

--explain writes <name>_explained.jpg showing which pixels pushed the model
towards its answer (for nudibranchs you'd hope to see the rhinophores and
gill plume light up; for flatworms the ruffled edge and pseudotentacles).
"""

import argparse
import io
import json
import os
import urllib.request

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras


def load_image(src, size):
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"User-Agent": "image-classifier/1.0"})
        data = urllib.request.urlopen(req, timeout=30).read()
        img = Image.open(io.BytesIO(data))
    else:
        img = Image.open(src)
    img = img.convert("RGB")
    return img, np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32)[None]


def grad_cam(model, x, class_idx):
    backbone = next(l for l in model.layers if isinstance(l, keras.Model) and l.name != "augment")
    gap = next(l for l in model.layers if isinstance(l, keras.layers.GlobalAveragePooling2D))
    dense = next(l for l in model.layers if isinstance(l, keras.layers.Dense))
    with tf.GradientTape() as tape:
        feats = backbone(x, training=False)
        tape.watch(feats)
        score = dense(gap(feats))[:, class_idx]
    grads = tape.gradient(score, feats)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(feats * weights, axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8)


def colormap(h):
    """0 -> dark blue, 0.5 -> green/yellow, 1 -> red (a small 'jet'-style ramp)."""
    r = np.clip(1.5 - np.abs(4 * h - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * h - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * h - 1), 0, 1)
    return np.stack([r, g, b], -1) * 255


def overlay(img, cam):
    """Original photo on the left, photo + heatmap on the right."""
    heat = Image.fromarray(np.uint8(cam * 255)).resize(img.size, Image.BILINEAR)
    h = np.asarray(heat, dtype=np.float32) / 255.0
    base = np.asarray(img, dtype=np.float32)
    mixed = Image.fromarray(np.uint8(np.clip(0.5 * base + 0.5 * colormap(h), 0, 255)))
    out = Image.new("RGB", (img.width * 2 + 8, img.height), "white")
    out.paste(img, (0, 0))
    out.paste(mixed, (img.width + 8, 0))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+", help="image files or URLs")
    p.add_argument("--models", default="models")
    p.add_argument("--explain", action="store_true", help="save a Grad-CAM heatmap next to each image")
    args = p.parse_args()

    with open(os.path.join(args.models, "labels.json")) as f:
        info = json.load(f)
    names, size = info["class_names"], info["img_size"]
    model = keras.models.load_model(os.path.join(args.models, "model.keras"))

    for src in args.images:
        img, x = load_image(src, size)
        probs = model.predict(x, verbose=0)[0]
        best = int(probs.argmax())
        detail = "  ".join(f"{n}={pr:.1%}" for n, pr in zip(names, probs))
        print(f"{src}\n  -> {names[best].upper()} ({probs[best]:.1%})   [{detail}]")
        if args.explain:
            stem = os.path.splitext(os.path.basename(src.split("?")[0]))[0] or "image"
            out = f"{stem}_explained.jpg"
            overlay(img, grad_cam(model, x, best)).save(out, quality=90)
            print(f"  heatmap saved to {out}")


if __name__ == "__main__":
    main()
