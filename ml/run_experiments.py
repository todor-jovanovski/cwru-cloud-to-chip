"""Regenerate metrics.csv from saved artifacts: the reproducible source of the spine table.

Per the project rules, the metrics table is never hand-edited; it is regenerated from artifacts
by the single evaluation runner. This script defines the canonical experiment set (one row per
artifact) and rewrites ml/results/metrics.csv from scratch by calling ml.eval.evaluate on each.

Sizes are measured on the **deployable** artifact for each tier so the comparison is fair:
Tier 1 uses the float32 .tflite (not the heavier .keras with training state), Tiers 2/3 use the
int8 .tflite. Device-measured latency rows (phone/ESP32) are appended separately by those tiers.

    python -m ml.run_experiments        # rebuild metrics.csv (PC-side accuracy + size spine)
"""

from __future__ import annotations

from pathlib import Path

from ml.eval import METRICS_CSV, append_metrics_row, evaluate

ART = Path("ml/results/artifacts")

# (artifact, tier, where, model label, notes)
EXPERIMENTS = [
    (ART / "cnn1d_baseline_f32.tflite", 1, "PC (float32 TFLite)", "baseline f32",
     "reference float32 baseline"),
    (ART / "cnn1d_baseline_int8.tflite", 2, "PC (int8 TFLite ref)", "baseline int8",
     "PTQ int8 of baseline; phone-tier reference"),
    (ART / "cnn1d_baseline_pruned50_int8.tflite", 2, "PC (int8 TFLite ref)",
     "baseline pruned50% int8", "magnitude prune 50% + PTQ int8"),
    (ART / "cnn1d_baseline_pruned70_int8.tflite", 2, "PC (int8 TFLite ref)",
     "baseline pruned70% int8", "magnitude prune 70% + PTQ int8"),
    (ART / "cnn1d_baseline_pruned90_int8.tflite", 2, "PC (int8 TFLite ref)",
     "baseline pruned90% int8", "magnitude prune 90% + PTQ int8 (past the knee)"),
    (ART / "cnn1d_esp_int8.tflite", 3, "PC (int8 TFLite ref)", "esp scaled int8",
     "scaled architecture + PTQ int8; ESP32-tier reference"),
]


def main() -> int:
    # Start a fresh table (header only); evaluate() + append_metrics_row rebuild it.
    METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    METRICS_CSV.write_text("")  # append_metrics_row writes the header on first write

    for artifact, tier, where, model, notes in EXPERIMENTS:
        if not artifact.exists():
            print(f"SKIP (missing): {artifact}")
            continue
        print(f"\n##### tier {tier}: {model} #####")
        row = evaluate(str(artifact), tier, where, model, split="test", notes=notes, runs=200)
        append_metrics_row(row)

    print(f"\nrebuilt {METRICS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
