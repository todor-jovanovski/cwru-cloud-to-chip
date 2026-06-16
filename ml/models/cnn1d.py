"""1D-CNN factory: the float32 baseline (Tier 1) and a deliberately tiny "esp" variant (Tier 3).

Both share the same shape, Conv1D blocks -> global average pooling -> dense softmax, so results
are comparable; they differ only in width/depth. Design constraints worth knowing:

* **Only TFLite-Micro-friendly ops.** Conv1D, BatchNorm (folds into the conv at int8 time),
  ReLU, MaxPool1D, GlobalAveragePooling1D, Dense, Softmax. Nothing exotic that the micro
  interpreter would reject.
* **Downsample early on the esp variant.** The ESP32 has no vector acceleration and little SRAM,
  and the TFLite-Micro tensor arena is sized by the *largest* intermediate activation. A strided
  first conv collapses the 2048-sample input fast, keeping the arena (and latency) small.
* **GlobalAveragePooling instead of Flatten+Dense.** Far fewer parameters and a tiny final dense
  layer, which keeps the int8 model in the low tens of KB.
"""

from __future__ import annotations

from ml.data.windowing import WINDOW_LEN

N_CLASSES = 4


def _keras():
    import tensorflow as tf  # respects TF_USE_LEGACY_KERAS set in ml/__init__.py
    return tf.keras


def build_baseline(input_len: int = WINDOW_LEN, n_classes: int = N_CLASSES):
    """Tier-1 cloud model: roomy float32 1D-CNN. Accuracy first, size second."""
    k = _keras()
    L = k.layers
    inp = L.Input(shape=(input_len, 1), name="window")
    x = inp
    for filters, kernel, pool in [(16, 7, 4), (32, 5, 4), (64, 3, 2), (64, 3, 2)]:
        x = L.Conv1D(filters, kernel, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x)
        x = L.ReLU()(x)
        x = L.MaxPool1D(pool)(x)
    x = L.GlobalAveragePooling1D()(x)
    x = L.Dense(64, activation="relu")(x)
    out = L.Dense(n_classes, activation="softmax", name="probs")(x)
    return k.Model(inp, out, name="cnn1d_baseline")


def build_esp(input_len: int = WINDOW_LEN, n_classes: int = N_CLASSES):
    """Tier-3 scaled model: tiny, downsamples aggressively up front to fit ESP32 SRAM."""
    k = _keras()
    L = k.layers
    inp = L.Input(shape=(input_len, 1), name="window")
    # Strided first conv: 2048 -> 256 immediately, shrinking the largest activation 8x.
    x = L.Conv1D(8, 15, strides=8, padding="same", use_bias=False)(inp)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    x = L.MaxPool1D(4)(x)                      # 256 -> 64
    x = L.Conv1D(16, 3, padding="same", use_bias=False)(x)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    x = L.MaxPool1D(4)(x)                      # 64 -> 16
    x = L.GlobalAveragePooling1D()(x)
    out = L.Dense(n_classes, activation="softmax", name="probs")(x)
    return k.Model(inp, out, name="cnn1d_esp")


BUILDERS = {"baseline": build_baseline, "esp": build_esp}


def build_model(variant: str = "baseline", **kw):
    if variant not in BUILDERS:
        raise ValueError(f"unknown variant {variant!r}; choose from {list(BUILDERS)}")
    return BUILDERS[variant](**kw)


if __name__ == "__main__":
    for name in BUILDERS:
        m = build_model(name)
        params = m.count_params()
        print(f"{name:9s}: {params:>7d} params")
        m.summary()
        print()
