"""Train the classifier on the folders fetch_data.py made.

    data/train/<label>/*.jpg
    data/val/<label>/*.jpg
    data/test/<label>/*.jpg

Transfer learning in two stages (works fine on a laptop CPU):
  1. freeze an ImageNet-pretrained EfficientNetV2-B0 and train a new head,
  2. unfreeze the top of the backbone and fine-tune with a small learning rate.

Usage:
    python train.py
    python train.py --epochs-head 4 --epochs-finetune 16 --unfreeze 150
"""

import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def load_split(root, split, img_size, batch, shuffle, class_names=None):
    return keras.utils.image_dataset_from_directory(
        os.path.join(root, split), image_size=(img_size, img_size), batch_size=batch,
        shuffle=shuffle, seed=42, class_names=class_names, label_mode="int")


def build_model(n_classes, img_size):
    augment = keras.Sequential([
        # underwater / microscope photos have no fixed "up", so flip both ways
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.2),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.15),
    ], name="augment")
    backbone = keras.applications.EfficientNetV2B0(
        include_top=False, weights="imagenet", input_shape=(img_size, img_size, 3),
        include_preprocessing=True)  # takes raw 0-255 pixels
    backbone.trainable = False

    inputs = keras.Input((img_size, img_size, 3))
    x = augment(inputs)
    x = backbone(x, training=False)  # keep BatchNorm in inference mode even when fine-tuning
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs), backbone


def evaluate(model, ds, class_names):
    y_true, y_prob = [], []
    for x, y in ds:
        y_true.append(y.numpy())
        y_prob.append(model.predict_on_batch(x))
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_prob).argmax(1)
    n = len(class_names)
    cm = np.zeros((n, n), int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per_class = {}
    for i, c in enumerate(class_names):
        prec = cm[i, i] / max(cm[:, i].sum(), 1)
        rec = cm[i, i] / max(cm[i, :].sum(), 1)
        per_class[c] = {"precision": round(float(prec), 4), "recall": round(float(rec), 4),
                        "f1": round(float(2 * prec * rec / max(prec + rec, 1e-9)), 4),
                        "support": int(cm[i, :].sum())}
    return {"accuracy": round(float((y_true == y_pred).mean()), 4),
            "per_class": per_class, "confusion_matrix": cm.tolist(),
            "confusion_matrix_rows_true_cols_pred": class_names}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="models")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs-head", type=int, default=4)
    p.add_argument("--epochs-finetune", type=int, default=16)
    p.add_argument("--unfreeze", type=int, default=150, help="backbone layers to fine-tune")
    args = p.parse_args()
    keras.utils.set_random_seed(42)
    os.makedirs(args.out, exist_ok=True)

    train = load_split(args.data, "train", args.img_size, args.batch, True)
    class_names = train.class_names
    val = load_split(args.data, "val", args.img_size, args.batch, False, class_names)
    test = load_split(args.data, "test", args.img_size, args.batch, False, class_names)
    print("classes:", class_names)

    # balance the loss if one class has more photos than the other
    counts = np.zeros(len(class_names))
    for _, y in train.unbatch():
        counts[int(y)] += 1
    class_weight = {i: float(counts.sum() / (len(counts) * c)) for i, c in enumerate(counts)}
    print("train counts:", dict(zip(class_names, counts.astype(int).tolist())), "weights:", class_weight)

    AUTOTUNE = tf.data.AUTOTUNE
    train = train.prefetch(AUTOTUNE)
    val = val.cache().prefetch(AUTOTUNE)
    test = test.prefetch(AUTOTUNE)

    model, backbone = build_model(len(class_names), args.img_size)
    ckpt = os.path.join(args.out, "model.keras")
    callbacks = [
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ]

    print("\n== stage 1: train the new head (backbone frozen) ==")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    h1 = model.fit(train, validation_data=val, epochs=args.epochs_head,
                   class_weight=class_weight, callbacks=callbacks)

    print(f"\n== stage 2: fine-tune the top {args.unfreeze} backbone layers ==")
    backbone.trainable = True
    for layer in backbone.layers[:-args.unfreeze]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    h2 = model.fit(train, validation_data=val, epochs=args.epochs_head + args.epochs_finetune,
                   initial_epoch=len(h1.history["loss"]), class_weight=class_weight,
                   callbacks=callbacks)

    model = keras.models.load_model(ckpt)  # best checkpoint by val accuracy
    print("\n== held-out test set (photographers never seen in training) ==")
    metrics = evaluate(model, test, class_names)
    metrics["val"] = evaluate(model, val, class_names)["accuracy"]
    metrics["history"] = {k: [round(float(v), 4) for v in h1.history[k] + h2.history[k]]
                          for k in h1.history}
    print(json.dumps({k: metrics[k] for k in ("accuracy", "per_class", "confusion_matrix")}, indent=2))

    with open(os.path.join(args.out, "labels.json"), "w") as f:
        json.dump({"class_names": class_names, "img_size": args.img_size}, f, indent=2)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"saved {ckpt}")


if __name__ == "__main__":
    main()
