"""Smoke-test the Tier 1 endpoint with a real held-out test window.

Pulls one window from the frozen test split (raw, un-normalized, the server normalizes), POSTs
it to /predict, and prints the verdict next to the true label.

    uvicorn backend.app:app            # in one terminal
    python backend/sample_request.py   # in another
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as a plain script (python backend/sample_request.py) from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from ml.data.cwru_manifest import CLASSES, recording_by_file_id
from ml.data.dataset import load_manifest
from ml.data.windowing import WINDOW_LEN, load_de_signal

URL = "http://localhost:8000/predict"
RAW_DIR = "data/raw"


def first_test_window():
    """One raw (un-normalized) 2048-sample window from the first test recording."""
    manifest = load_manifest()
    entry = manifest["splits"]["test"][0]
    rec = recording_by_file_id(entry["file_id"])
    sig = load_de_signal(RAW_DIR, rec)
    return sig[:WINDOW_LEN].tolist(), rec.label


def main() -> int:
    samples, true_label = first_test_window()
    try:
        r = requests.post(URL, json={"samples": samples}, timeout=30)
        r.raise_for_status()
    except requests.RequestException as e:
        print(f"request failed (is the server running?): {e}", file=sys.stderr)
        return 1
    out = r.json()
    print(f"true label : {true_label}")
    print(f"predicted  : {out['label']}  (confidence {out['confidence']:.3f})")
    print(f"probs      : " + ", ".join(f"{c}={out['probabilities'][c]:.3f}" for c in CLASSES))
    print("MATCH" if out["label"] == true_label else "MISMATCH")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
