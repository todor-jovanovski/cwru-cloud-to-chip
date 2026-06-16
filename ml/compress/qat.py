"""Quantization-aware training (optional): for when post-training int8 costs too much accuracy.

QAT inserts fake-quant nodes during training so the model learns weights robust to int8 rounding.
It's more expensive than PTQ, so we only reach for it if PTQ on a model (typically the tiny esp
variant) drops macro-F1 more than we like. Output is a fully int8 .tflite, same format as PTQ, so
eval.py and the ESP32 path treat it identically.

    python -m ml.compress.qat --in ml/results/artifacts/cnn1d_esp.keras \
                              --out ml/results/artifacts/cnn1d_esp_qat_int8.tflite --epochs 15
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ml.compress.ptq import representative_dataset
from ml.data.dataset import make_tf_dataset


def qat_int8(keras_path: str, out_path: str, epochs: int, batch_size: int) -> Path:
    import tensorflow as tf
    import tensorflow_model_optimization as tfmot

    base = tf.keras.models.load_model(keras_path)
    qat_model = tfmot.quantization.keras.quantize_model(base)
    qat_model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    qat_model.fit(
        make_tf_dataset("train", batch_size=batch_size, shuffle=True),
        epochs=epochs,
        verbose=2,
    )

    conv = tf.lite.TFLiteConverter.from_keras_model(qat_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: representative_dataset(300)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tflite = conv.convert()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(tflite)
    print(f"wrote {out}  ({len(tflite) / 1024:.1f} KB int8, QAT)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="keras_in", required=True)
    ap.add_argument("--out", dest="tflite_out", required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)
    qat_int8(args.keras_in, args.tflite_out, args.epochs, args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
