"""Post-training int8 quantization (float32 -> int8): the cheapest compression win.

We do FULL integer quantization (int8 weights AND int8 input/output), which is what TFLite-Micro
on the ESP32 requires. A small "representative dataset" of real training windows lets the
converter observe activation ranges and pick per-tensor scales; without it, only weights would be
quantized and the ESP32 path wouldn't work.

    python -m ml.compress.ptq --in ml/results/artifacts/cnn1d_baseline.keras \
                              --out ml/results/artifacts/cnn1d_baseline_int8.tflite
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml.data.dataset import load_split


def representative_dataset(n_samples: int = 300):
    """Yield single float32 windows from the TRAIN split for activation-range calibration."""
    X, _ = load_split("train")
    idx = np.random.default_rng(0).choice(len(X), size=min(n_samples, len(X)), replace=False)
    for i in idx:
        yield [X[i:i + 1].astype(np.float32)]


def quantize_int8(keras_path: str, out_path: str, n_calib: int = 300) -> Path:
    import tensorflow as tf

    model = tf.keras.models.load_model(keras_path)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: representative_dataset(n_calib)
    # Force full int8 so the model runs on TFLite-Micro (no float fallback ops).
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8

    tflite = conv.convert()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(tflite)
    print(f"wrote {out}  ({len(tflite) / 1024:.1f} KB int8)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="keras_in", required=True)
    ap.add_argument("--out", dest="tflite_out", required=True)
    ap.add_argument("--n-calib", type=int, default=300)
    args = ap.parse_args(argv)
    quantize_int8(args.keras_in, args.tflite_out, args.n_calib)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
