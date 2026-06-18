# Bearing fault classification, from cloud to microcontroller

Classifies rolling element bearing faults from motor vibration signals using a 1D CNN, then
deploys the same trained model at three sizes: float32 behind a FastAPI endpoint, int8 on an
Android phone, and a 7.3 KB int8 build on an ESP32.

The data is the CWRU bearing dataset, accelerometer recordings from a motor with seeded faults
at four motor loads. The model reads a 2048 sample window of the drive end signal and predicts
one of four states: normal, inner race, outer race, or ball.

Measured results for every model and compression setting are in
[docs/results-table.md](docs/results-table.md).

## Requirements

* Python 3.12
* About 160 MB of disk for the dataset
* Per tier, optionally: Android Studio for the phone app, ESP-IDF 5.x for the firmware

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running the pipeline

```bash
python -m ml.data.download            # fetch the CWRU recordings into data/raw/
python -m ml.data.splits              # build and freeze the train/val/test split
python -m ml.data.dataset --report    # print class balance, check for leakage

python -m ml.train --model baseline   # float32 baseline
python -m ml.train --model esp        # smaller variant sized for the ESP32

python -m ml.run_experiments          # score every artifact, rewrite metrics.csv
python -m ml.plots                    # render the curves
```

`run_experiments` writes `ml/results/metrics.csv` plus a per class report and confusion matrix
for each model under `ml/results/reports/`. Nothing in those files is hand edited.

To score a single artifact:

```bash
python -m ml.eval --artifact ml/results/artifacts/cnn1d_baseline.keras \
                  --tier 1 --where "PC (float32 Keras)" --model "baseline f32"
```

## Tests

```bash
python -m pytest tests/
```

The suite covers the split logic: that no recording appears in two splits, that the test set
comes from a motor load never trained on, that every split contains every class, and that the
leakage guard raises when handed a deliberately corrupted split.

## How the split works

Vibration recordings are highly self similar, so splitting windows at random puts near duplicate
slices into both train and test and inflates accuracy. This project assigns whole recordings by
motor load instead: train on 0 and 1 hp, validate on 2 hp, test on 3 hp. The test set is
therefore an operating condition the model never saw. The split is frozen to
`data/processed/split_manifest.json`, and `assert_no_recording_overlap` runs on every load, not
only when the split is first built.

## The three tiers

| Tier | Target | Code | Model |
|------|--------|------|-------|
| 1 | Cloud or PC | [backend/](backend/) | float32, served by FastAPI |
| 2 | Android phone | [mobile/android/](mobile/android/) | int8 TFLite, pruned |
| 3 | ESP32 | [firmware/esp32-cwru/](firmware/esp32-cwru/) | scaled int8, TFLite Micro |

Tier 1:

```bash
uvicorn backend.app:app
python backend/sample_request.py
```

Tier 2: open `mobile/android` in Android Studio. The phone receives windows from the ESP32 over
BLE and classifies them locally. See [mobile/android/README.md](mobile/android/README.md).

Tier 3: build and flash using [docs/esp32-runbook.md](docs/esp32-runbook.md). The chip runs
inference over stored test windows and reports its own latency over serial.

## Layout

```
ml/           training, compression, evaluation
  data/       download, windowing, split, dataset loading
  models/     the 1D CNN factory (baseline and esp variants)
  compress/   post training quantization, pruning, QAT, TFLite export
  eval.py     the single evaluation runner
  results/    metrics.csv, reports/, plots/
backend/      tier 1 FastAPI service
mobile/       tier 2 Android app
firmware/     tier 3 ESP32 project
tests/        split integrity tests
docs/         results, quantization notes, ESP32 runbook
data/         downloaded and processed data (not tracked)
```

## Documentation

* [docs/results-table.md](docs/results-table.md), every measurement and what it supports
* [docs/quantization.md](docs/quantization.md), how int8 conversion works here and why the
  ESP32 needs pre quantized input
* [docs/esp32-runbook.md](docs/esp32-runbook.md), installing ESP-IDF, building, flashing
* [docs/overview.md](docs/overview.md), how the pieces fit together
