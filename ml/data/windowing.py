"""Turn raw vibration recordings into fixed-length, labeled, normalized windows.

A "window" is a contiguous slice of the drive-end accelerometer signal, the unit the 1D-CNN
classifies. Choices that matter:

* **WINDOW_LEN = 2048 samples** (~0.17 s at 12 kHz). Long enough to span several shaft
  revolutions (~1797 rpm => ~400 samples/rev), so a window contains multiple fault impacts.
* **Per-window z-normalization.** Each window is standardized to zero mean / unit variance.
  This removes per-recording amplitude/gain differences so the model keys on *shape* (the fault
  signature), not absolute level, and it's trivially reproducible on-device (mean/var of 2048
  samples) for the ESP32 tier.
* **Stride controls overlap.** Training uses overlapping windows (cheap augmentation); val/test
  use non-overlapping windows so we never report accuracy on near-duplicate slices.

Loading and windowing live here; *which recordings* go to each split lives in splits.py.
"""

from __future__ import annotations

import numpy as np
from scipy.io import loadmat

from ml.data.cwru_manifest import Recording

WINDOW_LEN = 2048
TRAIN_STRIDE = 512    # 75% overlap -> more training windows
EVAL_STRIDE = 2048    # no overlap for val/test -> honest counts


def load_de_signal(raw_dir, rec: Recording) -> np.ndarray:
    """Load the 1-D drive-end accelerometer signal for a recording as float32."""
    from pathlib import Path

    path = Path(raw_dir) / rec.filename
    mat = loadmat(path, variable_names=[rec.de_var])
    if rec.de_var not in mat:
        # A few files store the channel under a slightly different stem; fall back to any *_DE_time.
        de_keys = [k for k in mat if k.endswith("_DE_time")]
        if not de_keys:
            raise KeyError(f"{path.name}: no drive-end variable (looked for {rec.de_var})")
        sig = mat[de_keys[0]]
    else:
        sig = mat[rec.de_var]
    return np.asarray(sig, dtype=np.float32).reshape(-1)


def window_signal(signal: np.ndarray, stride: int, window_len: int = WINDOW_LEN) -> np.ndarray:
    """Slice a 1-D signal into (n_windows, window_len) with the given stride. No normalization."""
    n = signal.shape[0]
    if n < window_len:
        return np.empty((0, window_len), dtype=np.float32)
    starts = range(0, n - window_len + 1, stride)
    return np.stack([signal[s:s + window_len] for s in starts]).astype(np.float32)


def normalize_window(window: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-window z-normalization (zero mean, unit variance). Works on (..., window_len)."""
    mean = window.mean(axis=-1, keepdims=True)
    std = window.std(axis=-1, keepdims=True)
    return (window - mean) / (std + eps)


def windows_for_recording(raw_dir, rec: Recording, stride: int) -> np.ndarray:
    """Full path: load -> window -> normalize. Returns (n_windows, WINDOW_LEN) float32."""
    sig = load_de_signal(raw_dir, rec)
    win = window_signal(sig, stride=stride)
    return normalize_window(win)
