"""Tier 1: the cloud/PC endpoint.

A minimal FastAPI service that wraps the float32 baseline model: POST a 2048-sample vibration
window, get back the predicted bearing-fault class and confidence. This is "Tier 1 complete on
the model side", the same model eval.py scored, now behind an HTTP endpoint.

The window is normalized server-side with the *exact same* per-window z-normalization used in
training (ml.data.windowing.normalize_window), so clients send raw samples and can't accidentally
diverge from the training preprocessing.

    uvicorn backend.app:app --reload
    curl -s localhost:8000/healthz
    python backend/sample_request.py        # sends a real test window
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Match training preprocessing exactly.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from ml.data.cwru_manifest import CLASSES  # noqa: E402
from ml.data.windowing import WINDOW_LEN, normalize_window  # noqa: E402

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "ml/results/artifacts/cnn1d_baseline.keras"))

app = FastAPI(title="Bearing Fault Classifier (Tier 1)", version="1.0")
_model = None


def get_model():
    global _model
    if _model is None:
        import tensorflow as tf

        if not MODEL_PATH.exists():
            raise RuntimeError(f"model not found at {MODEL_PATH}; train it first (ml.train)")
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


class WindowRequest(BaseModel):
    samples: list[float] = Field(..., description=f"raw vibration window, {WINDOW_LEN} samples")


class Prediction(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model": str(MODEL_PATH), "window_len": WINDOW_LEN, "classes": CLASSES}


@app.post("/predict", response_model=Prediction)
def predict(req: WindowRequest):
    if len(req.samples) != WINDOW_LEN:
        raise HTTPException(422, f"expected {WINDOW_LEN} samples, got {len(req.samples)}")
    window = np.asarray(req.samples, dtype=np.float32)
    x = normalize_window(window)[np.newaxis, :, np.newaxis]  # (1, WINDOW_LEN, 1)

    probs = get_model().predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return Prediction(
        label=CLASSES[idx],
        confidence=float(probs[idx]),
        probabilities={c: float(p) for c, p in zip(CLASSES, probs)},
    )
