"""Magnitude pruning at several sparsity levels (tfmot) to find the accuracy knee.

Magnitude pruning zeroes the smallest-magnitude weights and fine-tunes so the network recovers.
At a given target sparsity (e.g. 0.7 => 70% of weights forced to zero), we:
    1. wrap the trained model with a PolynomialDecay pruning schedule,
    2. fine-tune for a few epochs on the train split,
    3. strip the pruning wrappers, leaving a normal Keras model with many exact zeros.

Pruning alone doesn't shrink a dense .keras on disk (zeros still stored), but it (a) compresses
well, and (b) combines with int8 PTQ for the deployed model. We run a sweep so the
accuracy-vs-sparsity curve shows where accuracy falls off.

    python -m ml.compress.prune --in ml/results/artifacts/cnn1d_baseline.keras \
                                --sparsity 0.5 0.7 0.9 --epochs 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml.data.dataset import load_split, make_tf_dataset

ARTIFACT_DIR = Path("ml/results/artifacts")


def prune_to_sparsity(keras_path: str, sparsity: float, epochs: int, batch_size: int) -> Path:
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot

    base = tf.keras.models.load_model(keras_path)
    train_ds = make_tf_dataset("train", batch_size=batch_size, shuffle=True)
    steps_per_epoch = int(np.ceil(len(load_split("train")[1]) / batch_size))

    prune_low_magnitude = tfmot.sparsity.keras.prune_low_magnitude
    schedule = tfmot.sparsity.keras.PolynomialDecay(
        initial_sparsity=0.0,
        final_sparsity=sparsity,
        begin_step=0,
        end_step=steps_per_epoch * epochs,
    )
    model = prune_low_magnitude(base, pruning_schedule=schedule)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        epochs=epochs,
        callbacks=[tfmot.sparsity.keras.UpdatePruningStep()],
        verbose=2,
    )

    stripped = tfmot.sparsity.keras.strip_pruning(model)
    out = ARTIFACT_DIR / f"{Path(keras_path).stem}_pruned{int(sparsity * 100)}.keras"
    stripped.save(out)

    # Report achieved sparsity as a sanity check.
    zeros = total = 0
    for w in stripped.get_weights():
        zeros += int(np.sum(w == 0))
        total += w.size
    print(f"saved {out}  (achieved global sparsity {zeros / total:.1%})")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="keras_in", required=True)
    ap.add_argument("--sparsity", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)
    for s in args.sparsity:
        print(f"\n=== pruning to {s:.0%} sparsity ===")
        prune_to_sparsity(args.keras_in, s, args.epochs, args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
