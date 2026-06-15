"""Materialize windows for each split from the FROZEN manifest, and build tf.data pipelines.

Everything downstream (training, PTQ calibration, evaluation at every tier) pulls its data
through here, so the exact same windows/labels are used consistently. The held-out test split
is only realized when explicitly requested with split="test".

    python -m ml.data.dataset --report   # class balance per split + leak assertion
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from ml.data.cwru_manifest import CLASS_TO_IDX, recording_by_file_id
from ml.data.splits import MANIFEST_PATH, assert_no_recording_overlap
from ml.data.windowing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW_LEN, windows_for_recording

RAW_DIR = Path("data/raw")


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"{MANIFEST_PATH} not found. Run `python -m ml.data.splits` first."
        )
    manifest = json.loads(MANIFEST_PATH.read_text())
    assert_no_recording_overlap(manifest)  # re-verify every time we load
    return manifest


def load_split(split: str, manifest: dict | None = None):
    """Return (X, y) for a split. X: (N, WINDOW_LEN, 1) float32, y: (N,) int64.

    Training split uses overlapping windows; val/test use non-overlapping windows.
    """
    manifest = manifest or load_manifest()
    stride = TRAIN_STRIDE if split == "train" else EVAL_STRIDE

    xs, ys = [], []
    for entry in manifest["splits"][split]:
        rec = recording_by_file_id(entry["file_id"])
        win = windows_for_recording(RAW_DIR, rec, stride=stride)  # (n, WINDOW_LEN)
        if win.size == 0:
            continue
        xs.append(win)
        ys.append(np.full(win.shape[0], CLASS_TO_IDX[rec.label], dtype=np.int64))

    X = np.concatenate(xs, axis=0)[..., np.newaxis].astype(np.float32)  # add channel dim
    y = np.concatenate(ys, axis=0)
    return X, y


def make_tf_dataset(split: str, batch_size: int = 64, shuffle: bool = None):
    """tf.data.Dataset of (window, label). Imports TF lazily so non-TF tools stay light."""
    import tensorflow as tf

    if shuffle is None:
        shuffle = split == "train"
    X, y = load_split(split)
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(min(len(y), 8192), reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def report() -> None:
    manifest = load_manifest()
    classes = manifest["classes"]
    print(f"window_len={WINDOW_LEN}  train_stride={TRAIN_STRIDE}  eval_stride={EVAL_STRIDE}")
    grand = 0
    for split in ("train", "val", "test"):
        X, y = load_split(split, manifest)
        counts = Counter(y.tolist())
        grand += len(y)
        dist = " ".join(f"{classes[i]}={counts.get(i, 0)}" for i in range(len(classes)))
        print(f"  {split:5s}: {len(y):6d} windows | X{tuple(X.shape)} | {dist}")
    print(f"  total: {grand} windows")
    print("\nOK: windows materialized from frozen manifest; no recording overlap across splits.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", action="store_true", help="print per-split class balance")
    args = ap.parse_args(argv)
    if args.report:
        report()
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
