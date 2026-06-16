"""THE single evaluation runner: produces all four table numbers, identically, at every tier.

For any artifact (float32 Keras, int8 TFLite, pruned, or scaled) it reports:
    accuracy   macro-F1 on the frozen test split (sklearn)
    size       on-disk model size in KB
    latency    median single-window inference time in ms (PC-side reference)
and appends one row to ml/results/metrics.csv plus a full per-class report and confusion matrix
to ml/results/reports/.

Accuracy and size are properties of the artifact, so measuring them once here holds for every
tier. Latency is a property of the hardware: the number this runner reports is a PC reference
only, and each tier's real on-device latency has to be measured on that device and recorded with
the same columns.

    python -m ml.eval --artifact ml/results/artifacts/cnn1d_baseline.keras --tier 1 \
                      --where "PC (float32 Keras)" --model "baseline f32"
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from ml.data.cwru_manifest import CLASSES
from ml.data.dataset import load_split
from ml.inference import load_predictor

METRICS_CSV = Path("ml/results/metrics.csv")
REPORTS_DIR = Path("ml/results/reports")
FIELDS = ["tier", "where", "model", "macro_f1", "size_kb", "latency_ms", "notes"]


def measure_latency_ms(predictor, sample: np.ndarray, runs: int = 200, warmup: int = 20) -> float:
    for _ in range(warmup):
        predictor.predict_one(sample)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        predictor.predict_one(sample)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def write_report(model_name: str, body: str) -> Path:
    """Persist the per-class report and confusion matrix next to the metrics row.

    A single macro-F1 cannot show *where* a model's remaining errors fall, and on a test set this
    close to ceiling that distinction is the whole story. A score of 1.0000 is only interpretable
    alongside the matrix proving it really is 769/769. Printing these to stdout threw away the
    evidence the moment the terminal scrolled.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() else "-" for c in model_name).strip("-").lower()
    path = REPORTS_DIR / f"{slug}.txt"
    path.write_text(body, encoding="utf-8")
    return path


def append_metrics_row(row: dict) -> None:
    exists = METRICS_CSV.exists() and METRICS_CSV.stat().st_size > 0
    with open(METRICS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(row)


def evaluate(artifact: str, tier: int, where: str, model_name: str, split: str,
             notes: str, runs: int) -> dict:
    X, y = load_split(split)
    predictor = load_predictor(artifact)

    probs = predictor.predict(X)
    preds = probs.argmax(axis=1)

    macro_f1 = f1_score(y, preds, average="macro")
    size_kb = Path(artifact).stat().st_size / 1024.0
    latency_ms = measure_latency_ms(predictor, X[0], runs=runs)

    report = "\n".join([
        f"artifact : {artifact}  ({predictor.kind})",
        f"split    : {split}  ({len(y)} windows)",
        f"macro-F1 : {macro_f1:.4f}",
        f"size     : {size_kb:.1f} KB",
        f"latency  : {latency_ms:.3f} ms / window (median of {runs}, PC reference)",
        "",
        classification_report(y, preds, target_names=CLASSES, digits=3, zero_division=0),
        "confusion matrix (rows=true, cols=pred):",
        str(confusion_matrix(y, preds)),
        "",
    ])
    print("\n" + report)
    print(f"report -> {write_report(model_name, report)}")

    row = {
        "tier": tier,
        "where": where,
        "model": model_name,
        "macro_f1": round(macro_f1, 4),
        "size_kb": round(size_kb, 1),
        "latency_ms": round(latency_ms, 3),
        "notes": notes,
    }
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", required=True, help=".keras / .h5 / .tflite to evaluate")
    ap.add_argument("--tier", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--where", default="PC", help="human label for the 'where it runs' column")
    ap.add_argument("--model", default="", help="human label for the model column")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--notes", default="")
    ap.add_argument("--runs", type=int, default=200, help="latency timing iterations")
    ap.add_argument("--no-write", action="store_true", help="evaluate but don't append a row")
    args = ap.parse_args(argv)

    model_name = args.model or Path(args.artifact).stem
    row = evaluate(args.artifact, args.tier, args.where, model_name, args.split,
                   args.notes, args.runs)
    if args.no_write:
        print("\n(--no-write: metrics.csv not modified)")
    else:
        append_metrics_row(row)
        print(f"\nappended row to {METRICS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
