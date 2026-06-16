"""Train a float32 model on the frozen train split, checkpointing best val macro-F1.

The val split (load 2 hp) is a held-out operating condition, so val macro-F1 is an honest early
read on generalization, we select the checkpoint on it. The test split stays untouched until
eval.py. Class imbalance (few "normal" recordings) is handled with class weights so the model
can't win by ignoring the minority class; macro-F1 (not accuracy) is the selection metric for
the same reason.

    python -m ml.train --model baseline
    python -m ml.train --model esp --epochs 40
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

from ml.data.dataset import load_split, make_tf_dataset
from ml.models.cnn1d import N_CLASSES, build_model

ARTIFACT_DIR = Path("ml/results/artifacts")


def _macro_f1_callback(val_X, val_y):
    import tensorflow as tf

    class MacroF1(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.best = -1.0
            self.best_weights = None

        def on_epoch_end(self, epoch, logs=None):
            preds = self.model.predict(val_X, verbose=0).argmax(axis=1)
            f1 = f1_score(val_y, preds, average="macro")
            logs = logs or {}
            logs["val_macro_f1"] = f1
            if f1 > self.best:
                self.best = f1
                self.best_weights = self.model.get_weights()
            print(f"  val_macro_f1={f1:.4f} (best {self.best:.4f})")

    return MacroF1()


def train(model_name: str, epochs: int, batch_size: int, lr: float) -> Path:
    import tensorflow as tf

    train_ds = make_tf_dataset("train", batch_size=batch_size, shuffle=True)
    val_X, val_y = load_split("val")

    model = build_model(model_name, n_classes=N_CLASSES)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    _, train_y = load_split("train")
    weights = compute_class_weight("balanced", classes=np.arange(N_CLASSES), y=train_y)
    class_weight = {i: float(w) for i, w in enumerate(weights)}
    print(f"class weights: {class_weight}")

    cb = _macro_f1_callback(val_X, val_y)
    model.fit(train_ds, epochs=epochs, class_weight=class_weight, callbacks=[cb], verbose=2)

    if cb.best_weights is not None:
        model.set_weights(cb.best_weights)  # restore best-val-macro-F1 checkpoint
    print(f"restored best val_macro_f1={cb.best:.4f}")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    out = ARTIFACT_DIR / f"{model.name}.keras"
    model.save(out)
    print(f"saved {out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="baseline", choices=["baseline", "esp"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args(argv)
    train(args.model, args.epochs, args.batch_size, args.lr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
