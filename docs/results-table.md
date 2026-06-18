# Results: the measurement spine

Regenerated from [`ml/results/metrics.csv`](../ml/results/metrics.csv) via
`python -m ml.run_experiments` and `python -m ml.plots`. Do not hand-edit numbers here.

## Headline table

| Tier | Deploys to | Model | macro-F1 | Size (KB) | PC latency (ms/window) | On-device latency |
|------|------------|-------|----------|-----------|------------------------|-------------------|
| 1 | Cloud / PC (FastAPI)   | baseline float32          | **0.9502** | 110.0 | 0.092 | n/a, this is the PC tier |
| 2 | Android phone (TFLite) | baseline int8, 50% pruned | **1.0000** | 40.9  | 0.059 | not yet measured |
| 3 | ESP32 (TFLite-Micro)   | esp scaled int8           | **0.9859** | **7.3** | 0.015 | not yet measured |

Every number here is produced on the PC by the single `eval.py` runner, scoring the same int8
artifacts that deploy to the phone and the chip. Accuracy and size travel with the artifact;
latency does not, so the on-device column is populated only by running the Android on-device eval
(`mobile/android`) and the ESP32 firmware (`firmware/esp32-cwru`) and recording what they report.
Until then it stays empty. A blank cell is honest where an estimate would not be.

## Full experiment log (every compression point)

| Tier | Model | macro-F1 | Size (KB) | Notes |
|------|-------|----------|-----------|-------|
| 1 | baseline f32              | 0.9502 | 110.0 | reference float32 baseline |
| 2 | baseline int8             | 0.9575 | 40.9  | PTQ int8, unchanged within noise |
| 2 | baseline pruned 50% int8  | 1.0000 | 40.9  | zero errors; see the saturation note |
| 2 | baseline pruned 70% int8  | 0.9718 | 40.9  | knee approaching |
| 2 | baseline pruned 90% int8  | 0.7064 | 40.9  | past the knee, accuracy cliff |
| 3 | esp scaled int8           | 0.9859 | 7.3   | 668-param architecture, not a pruned baseline |

The Size column reads **40.9 KB at every sparsity**. That is a real measurement, explained below.

## The two findings worth remembering

### 1. Pruning buys compressibility, not size

A dense int8 `.tflite` stores a pruned weight as an explicit zero, and a zero costs a byte like
any other. Magnitude pruning therefore leaves the on-disk artifact, and the SRAM it occupies
once resident, unchanged at 40.9 KB, from 0% sparsity through 90%. What does fall, the whole way
down, is the **gzipped** size, because runs of zeros compress. That is worth real bandwidth when
pushing a model over BLE or an OTA update, and worth nothing at all for fitting it into a
microcontroller's memory.

The 15× reduction that actually mattered came from **architecture scaling**: the `esp` variant is
a different, deliberately tiny 668-parameter model (110 KB → 7.3 KB), not a pruned baseline.
Conflating "pruned" with "smaller" is the mistake this table exists to prevent.

### 2. The accuracy column has run out of headroom

The 50%-pruned model scores macro-F1 = 1.0000: **zero errors on all 769 test windows.** That is a
property of the benchmark, not of the model.

- CWRU's four-class problem is well separated; near-ceiling scores are expected and well
  documented in the literature.
- The sweep is non-monotonic: 0.9575 unpruned, 1.0000 at 50%, 0.9718 at 70%. There is no
  mechanism by which 50% pruning makes a model flawless while 70% makes it worse than no pruning
  at all. That shape is variance.
- Every row is a single training run. There is no seed control or averaging anywhere in `ml/`, so
  these differences carry no error bars.

**What the data supports:** int8 quantization and pruning to ~70% cost no measurable accuracy on
this task, and the 90% cliff is large enough to be signal rather than noise.

**What it does not support:** any ranking among the three headline models, including the tempting
claim that the 7.3 KB model "out-generalizes" the 110 KB baseline. On a test set where a mid-sized
model gets everything right, that ordering cannot be distinguished from noise.

Two changes would fix this. Folding fault *severity* into the label set turns four well separated
classes into ten overlapping ones, which gives the benchmark headroom again. Reporting mean and
standard deviation across several seeds would put error bars on what is left. Both are the
natural next iteration.

### Regenerating the evidence

`eval.py` prints a per-class report and a confusion matrix for every artifact and writes them to
`ml/results/reports/<model>.txt` alongside the `metrics.csv` row:

```bash
python -m ml.run_experiments     # rewrites metrics.csv and ml/results/reports/
```

Those matrices are the direct evidence for the saturation claim: they show *where* the remaining
errors fall, which a single macro-F1 cannot.

## Plots

![accuracy vs sparsity](../ml/results/plots/accuracy_vs_sparsity.png)

*Accuracy holds to ~70% sparsity then collapses by 90%; gzipped size (right axis) falls the whole
way while raw size never moves.*

![size vs accuracy](../ml/results/plots/size_vs_accuracy.png)

*The trade-off across tiers: the ESP32 model sits top-left, smallest, and indistinguishable from
the rest on accuracy.*

## Demos

- **Tier 1:** `uvicorn backend.app:app` + `python backend/sample_request.py` (verified: predicts
  `normal`, confidence 1.000)
- **Tier 2:** in `mobile/android`, tap "Run on-device eval" to print the phone latency
- **Tier 3:** in `firmware/esp32-cwru`, flash via [`esp32-runbook.md`](esp32-runbook.md) to print
  the on-chip latency
