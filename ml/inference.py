"""Unified predictors so eval.py treats every artifact identically (apples-to-apples numbers).

A Keras float32 model and an int8 TFLite model have very different call conventions, the latter
needs input quantized to int8 with a (scale, zero_point) and output dequantized. Hiding that here
means the single evaluation runner doesn't special-case tiers; it just asks for class predictions
and times one inference.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class KerasPredictor:
    """Float32 Keras model (Tier 1)."""

    kind = "keras"

    def __init__(self, path):
        import tensorflow as tf

        self.model = tf.keras.models.load_model(path)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, verbose=0)

    def predict_one(self, x: np.ndarray) -> np.ndarray:
        return self.model(x[np.newaxis, ...], training=False).numpy()[0]


class TFLitePredictor:
    """TFLite model (Tier 2/3). Transparently handles int8-quantized input/output."""

    kind = "tflite"

    def __init__(self, path):
        try:
            from tflite_runtime.interpreter import Interpreter  # lightweight, if present
        except ImportError:
            import tensorflow as tf  # TF 2.16 lazy-loads tf.lite; attribute access is the path
            Interpreter = tf.lite.Interpreter

        self.interp = Interpreter(model_path=str(path))
        self.interp.allocate_tensors()
        self.in_det = self.interp.get_input_details()[0]
        self.out_det = self.interp.get_output_details()[0]

    def _quantize_in(self, x: np.ndarray) -> np.ndarray:
        scale, zp = self.in_det["quantization"]
        if self.in_det["dtype"] in (np.int8, np.uint8) and scale != 0:
            x = np.round(x / scale + zp)
            info = np.iinfo(self.in_det["dtype"])
            x = np.clip(x, info.min, info.max)
        return x.astype(self.in_det["dtype"])

    def _dequantize_out(self, y: np.ndarray) -> np.ndarray:
        scale, zp = self.out_det["quantization"]
        if self.out_det["dtype"] in (np.int8, np.uint8) and scale != 0:
            return (y.astype(np.float32) - zp) * scale
        return y.astype(np.float32)

    def predict_one(self, x: np.ndarray) -> np.ndarray:
        xb = self._quantize_in(x[np.newaxis, ...])
        self.interp.set_tensor(self.in_det["index"], xb)
        self.interp.invoke()
        y = self.interp.get_tensor(self.out_det["index"])[0]
        return self._dequantize_out(y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        # TFLite interpreters run one sample at a time unless resized; keep it simple/honest.
        return np.stack([self.predict_one(x) for x in X])


def load_predictor(path):
    """Pick a predictor from the file extension."""
    suffix = Path(path).suffix.lower()
    if suffix == ".tflite":
        return TFLitePredictor(path)
    if suffix in (".keras", ".h5"):
        return KerasPredictor(path)
    raise ValueError(f"unsupported artifact type: {path}")
