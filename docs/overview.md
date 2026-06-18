# Project Overview: a guided tour

What the project is, how the pieces fit, and how to reproduce every number. For the results and
what they do (and don't) support see [`results-table.md`](results-table.md). For a deep dive on
quantization, the core technique here, see [`quantization.md`](quantization.md).

---

## 1. The one-sentence version

Train a 1D-CNN to classify bearing faults from vibration signals, then compress it progressively
for three deployment targets (cloud → phone → ESP32), scoring every variant with one runner
against one frozen test split to fill a table of **accuracy / size / latency / target**.

Accuracy and size are properties of the artifact and are measured once, on the PC. Latency is a
property of the hardware, so each tier's on-device latency has to be measured on that device , 
see [`results-table.md`](results-table.md) for which cells are filled.

## 2. The problem

The **CWRU** dataset is raw accelerometer time-series from a motor with seeded bearing faults. We
classify a short window of vibration into one of four states: **normal**, **inner-race fault**,
**outer-race fault**, **ball fault**. Why this is a good compression testbed: the signal is 1-D and
cheap to process, the classes have clear physical signatures, and the model is small enough to
plausibly run on a $5 microcontroller, so the cloud→chip journey is real, not contrived.

## 3. The one rule that makes the numbers trustworthy

**Split by operating condition, never by random window.** A vibration recording is highly
self-similar; if windows from the same recording land in both train and test, the model "passes" a
test it has effectively already seen, and accuracy is inflated. This is *the* classic way
bearing-fault papers fool themselves.

Our split assigns whole recordings to splits **by motor load**: train = {0,1 hp}, val = {2 hp},
test = {3 hp}. The test set is therefore an **operating condition the model never trained on**,
which is the honest generalization question. It is frozen in `data/processed/split_manifest.json`, and a hard
assertion (`assert_no_recording_overlap`) runs every time it loads. See
[`ml/data/splits.py`](../ml/data/splits.py).

> The payoff was visible immediately: the baseline scores **1.0 on validation** but **0.95 on the
> unseen-load test set**. That 5-point gap is the real generalization cost. A random-window split
> would have hidden it and reported ~1.0.

## 4. How data flows

```
CWRU .mat files                 ml/data/download.py      → data/raw/*.mat (40 recordings)
   → drive-end signal           ml/data/windowing.py     → 2048-sample, z-normalized windows
   → frozen split               ml/data/splits.py        → split_manifest.json (by load)
   → tensors                    ml/data/dataset.py       → (X, y) per split, tf.data pipelines
   → train float32              ml/train.py              → cnn1d_baseline.keras / cnn1d_esp.keras
   → compress                   ml/compress/{ptq,prune,qat,to_tflite}.py → *.tflite, model C array
   → measure (one runner)       ml/eval.py / run_experiments.py → metrics.csv
   → visualize                  ml/plots.py              → results/plots/*.png
```

Everything downstream pulls data through `dataset.load_split()`, so the exact same windows are used
for training, calibration, and evaluation, no accidental drift.

## 5. The three tiers

| Tier | Code | Model | What runs |
|------|------|-------|-----------|
| 1 cloud | [`backend/`](../backend/) | baseline float32 | FastAPI endpoint: POST a window → class + confidence |
| 2 phone | [`mobile/android/`](../mobile/android/) | baseline int8 (pruned) | Kotlin app: ESP streams windows over BLE → phone classifies with TFLite |
| 3 chip  | [`firmware/esp32-cwru/`](../firmware/esp32-cwru/) | esp scaled int8 (7.3 KB) | TFLite-Micro on a classic ESP32: on-chip inference, verdict over BLE |

The model gets smaller and the runtime gets cheaper as you go down, and the **single `eval.py`
runner** scores every tier the same way so the table is apples-to-apples.

## 6. The compression toolkit (the scientific core)

Each technique is applied and measured **separately** against the frozen test set, so its accuracy
cost is attributable:

- **Post-training int8 quantization** ([`ptq.py`](../ml/compress/ptq.py)): full integer (int8
  weights + int8 I/O, required for the ESP32), calibrated on 300 real training windows. ~3× smaller,
  accuracy unchanged (even slightly up, quantization as mild regularization). **Full deep-dive with
  the real scale/zero-point math:** [`quantization.md`](quantization.md).
- **Magnitude pruning** ([`prune.py`](../ml/compress/prune.py)): sweep 50/70/90% sparsity. Accuracy
  holds to ~70%, then falls off a cliff by 90%. Pruning doesn't shrink a dense int8 model, but it
  makes it far more **compressible** (gzip), which matters for shipping models over the air.
- **Architecture scaling** ([`cnn1d.py`](../ml/models/cnn1d.py)): a deliberately tiny `esp`
  variant (668 params) that downsamples hard up front to fit the ESP32. This, not pruning, is
  where the 15× size reduction came from (110 KB → 7.3 KB). It scores 0.9859, which on this
  saturated test set is indistinguishable from the baseline rather than better than it.
- **QAT** ([`qat.py`](../ml/compress/qat.py)): implemented but unused; PTQ already kept accuracy, so
  there was no problem to solve. Kept for a future model that regresses under PTQ.

## 7. Reproduce everything

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

python -m ml.data.download            # 40 CWRU .mat files (~160 MB)
python -m ml.data.splits              # freeze the leak-proof split
python -m ml.data.dataset --report    # assert no leakage; print class balance

python -m ml.train --model baseline   # float32 baseline
python -m ml.train --model esp        # scaled variant
python -m ml.compress.ptq   --in ml/results/artifacts/cnn1d_baseline.keras --out ml/results/artifacts/cnn1d_baseline_int8.tflite
python -m ml.compress.ptq   --in ml/results/artifacts/cnn1d_esp.keras      --out ml/results/artifacts/cnn1d_esp_int8.tflite
python -m ml.compress.prune --in ml/results/artifacts/cnn1d_baseline.keras --sparsity 0.5 0.7 0.9
python -m ml.compress.to_tflite --in ml/results/artifacts/cnn1d_baseline.keras --out ml/results/artifacts/cnn1d_baseline_f32.tflite

python -m ml.run_experiments          # rebuild metrics.csv from artifacts (the table)
python -m ml.plots                    # render the curves

# Tier-3 artifacts for firmware:
python -m ml.compress.to_tflite --to-c-array --in ml/results/artifacts/cnn1d_esp_int8.tflite --out firmware/esp32-cwru/main/model_data.cc
python -m ml.export_test_data         # on-chip test windows
```

Tier 1: `uvicorn backend.app:app` then `python backend/sample_request.py`.
Tier 2: open `mobile/android` in Android Studio (see its README).
Tier 3: flash the ESP32 with the step-by-step [`esp32-runbook.md`](esp32-runbook.md) (installs
ESP-IDF, builds, flashes, records the on-chip latency).

## 8. What reproduces, and how the device numbers are produced

- **The entire PC pipeline reproduces** from the commands above: leak-proof data, baseline, the full
  compression sweep, the table, the plots, and the Tier-1 endpoint.
- **The phone and ESP32 builds ship with their measurement harnesses.** Running them (their READMEs
  and the ESP32 runbook) produces the on-device latency; accuracy and size are fixed by the int8
  artifacts they share with the PC reference.

## 9. Honest caveats

- **The benchmark is saturated.** CWRU's coarse 4-class problem is well separated, and the
  50%-pruned model scores a perfect 1.0000, with zero errors on all 769 test windows. High scores
  are expected here, and the sweep is non-monotonic across sparsity from single unseeded runs, so
  the gaps between 0.95, 0.99 and 1.00 are not interpretable. The credibility of this project sits
  in the **method** (leak-proof splitting, one runner, attributable compression cost) rather than
  in the ranking. Folding fault *severity* into the label set would restore headroom.
- **The on-device latency cells are empty, deliberately.** The table carries a device number only
  when a device produced it. Everything currently reported is PC-measured.
- **No seed averaging.** Every row is one training run; nothing in `ml/` controls or sweeps the
  seed, so no result here comes with an error bar.
