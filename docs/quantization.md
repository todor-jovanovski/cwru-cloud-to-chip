# Quantization: the full detail

This is the deep-dive on how the float32 models become int8 models in this project: the math, the
exact conversion code, why each choice was made, and how the quantized model is consumed at
inference on PC, phone, and ESP32. All numbers below are the **real parameters** from the trained
models in this repo, not generic examples.

> TL;DR: we use **full-integer post-training quantization (PTQ)**, int8 weights *and* int8
> input/output, calibrated on real training windows. Weights are per-axis symmetric; activations
> are per-tensor asymmetric. It made the model 3–15× smaller with **no accuracy loss** (slightly
> *up*, even), and it's the form TFLite-Micro needs to run on the ESP32 with no floating point.

---

## 1. Why quantize at all

A float32 weight is 4 bytes; an int8 weight is 1 byte, so weights alone get **4× smaller**. But
the bigger prize for the ESP32 is *integer-only arithmetic*: a classic ESP32 has no FPU worth
relying on and no SIMD, so doing the convolutions in int8 integer math is both smaller **and**
faster, and TFLite-Micro's kernels are written for exactly that. Quantization is the bridge from "a
model that trains nicely in float" to "a model that runs on a $5 chip."

## 2. The core idea: an affine map between float and int8

Quantization represents a real number `r` with an 8-bit integer `q` through an **affine mapping**:

```
r = scale * (q - zero_point)            # dequantize
q = round(r / scale) + zero_point       # quantize   (then clip to [-128, 127])
```

- **`scale`** (a positive float) is the size of one integer step in real units.
- **`zero_point`** (an int8) is the integer that represents real `0.0`. It lets an asymmetric
  range (e.g. a ReLU output that's always ≥ 0) use the full int8 span.

There are two *flavors* of this map in the model, and the converter picks each deliberately:

### Activations: per-tensor, **asymmetric**
Every activation tensor (the input, and the output of each layer) gets **one** `(scale,
zero_point)` for the whole tensor. `zero_point` can be non-zero. Real values from this repo's `esp`
model:

```
INPUT  : int8, scale = 0.08557143, zero_point =   2     # one 2048-sample window
OUTPUT : int8, scale = 0.00390625, zero_point = -128    # the 4 softmax probabilities
```

### Weights: per-axis (per output channel), **symmetric**
Convolution weights get a **separate scale per output channel** and `zero_point = 0` (symmetric, so
the map is just `r = scale * q`). From the `esp` model's first conv (8 output channels) and the
baseline's 64-channel conv:

```
esp  conv weight  shape [16,1,3,8]  : PER-AXIS, 16 scales in [4.85e-3, 1.11e-2], all zero_point = 0
base conv weight  shape [64,1,3,64] : PER-AXIS, 64 scales in [9.52e-4, 2.81e-3], all zero_point = 0
```

**Why per-axis for weights?** Different output channels can have very different weight magnitudes;
forcing them to share one scale would waste int8 resolution on the small-magnitude channels and
hurt accuracy. A per-channel scale lets each filter use the full int8 range. This is the single
biggest reason PTQ keeps accuracy here. (Symmetric, zero_point 0, because weights are roughly
centered on zero, and symmetric math is cheaper in the kernel.)

> **A detail worth noticing:** both the `esp` and `baseline` models got the **exact same input
> scale (0.08557143)**. That's not a coincidence, every window is z-normalized to zero-mean /
> unit-variance *before* it reaches the model ([windowing.py](../ml/data/windowing.py)), so the
> input distribution is identical regardless of architecture, and calibration observes the same
> range. Normalizing the input made quantization's job stable and model-independent.

## 3. Why a "representative dataset" is required

Weight ranges are known statically (the weights are fixed after training). **Activation ranges are
not**, they depend on what data flows through. So to choose each activation's `scale`/`zero_point`,
the converter must *watch real data pass through the model* and record the min/max it sees. That's
the representative dataset.

In [ptq.py](../ml/compress/ptq.py), `representative_dataset()` yields **300 single windows drawn
from the TRAIN split**:

```python
def representative_dataset(n_samples=300):
    X, _ = load_split("train")
    idx = np.random.default_rng(0).choice(len(X), size=min(n_samples, len(X)), replace=False)
    for i in idx:
        yield [X[i:i+1].astype(np.float32)]
```

Two deliberate choices:
- **From train, never test.** Calibration *looks at* the data it's given; using test windows would
  leak the held-out set into the model-building process. Same leak-proofing discipline as the split.
- **A few hundred samples is enough.** We only need to estimate activation ranges, not retrain;
  300 windows spanning the training operating conditions cover the dynamic range well.

## 4. "Full-integer" specifically: and what we did *not* use

TFLite offers several quantization modes. We use the most aggressive, because the ESP32 demands it:

| mode | weights | activations | I/O | runs on TFLite-Micro? |
|------|---------|-------------|-----|------------------------|
| dynamic-range | int8 | float (on the fly) | float | ✗ (needs float kernels) |
| float16 | float16 | float16 | float | ✗ |
| **full integer (ours)** | **int8** | **int8** | **int8** | ✓ |

The three converter settings in [ptq.py](../ml/compress/ptq.py) that force full-integer:

```python
conv.optimizations = [tf.lite.Optimize.DEFAULT]                       # turn on quantization
conv.representative_dataset = lambda: representative_dataset(300)     # calibrate activations
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]  # int8 kernels ONLY (no float fallback)
conv.inference_input_type  = tf.int8                                  # the model ACCEPTS int8
conv.inference_output_type = tf.int8                                  # the model RETURNS int8
```

The `TFLITE_BUILTINS_INT8`-only line is the important one: it makes the converter **fail loudly**
rather than silently insert a float op the ESP32 can't run. The `inference_input_type/output_type =
int8` lines push the quantize/dequantize boundary out of the model and onto the caller, which is
why every client (Python/Kotlin/C) has to quantize its input and interpret int8 output. That's the
subject of the next section.

## 5. How the quantized model is used at inference (all three tiers)

The model now speaks int8 at its boundary, so each tier does the same little dance: **z-normalize →
quantize to int8 → invoke → interpret int8 output**. The normalization is identical to training;
only the language differs.

### PC: [inference.py](../ml/inference.py) (`TFLitePredictor`)
```python
x = round(x / in_scale + in_zero_point)          # to int8
x = clip(x, -128, 127).astype(int8)
... interpreter.invoke() ...
y = (y.astype(float32) - out_zero_point) * out_scale   # back to float probabilities
```

### Phone: [TfLiteClassifier.kt](../mobile/android/app/src/main/java/com/cwru/bearing/TfLiteClassifier.kt)
Same math in Kotlin, writing bytes into a direct `ByteBuffer`:
```kotlin
var q = Math.round(norm / inScale) + inZeroPoint
if (q < -128) q = -128 else if (q > 127) q = 127
input.put(q.toByte())
// ... run ...
val logits = FloatArray(4) { (output.get().toInt() - outZeroPoint) * outScale }
```
It reads the scales straight off the model with `getInputTensor(0).quantizationParams()`, no
hard-coded constants, so the app stays correct if you retrain and re-export.

### ESP32: windows are **pre-quantized on the PC**
The chip never sees floats. [export_test_data.py](../ml/export_test_data.py) quantizes each test
window to int8 using the model's own input `(scale, zero_point)` and bakes the resulting bytes into
flash, so the firmware just copies them into the input tensor:
```cpp
for (int i = 0; i < kWindowLen; ++i) input->data.int8[i] = kTestWindows[w][i];
interpreter.Invoke();
```
And the output is read **without dequantizing**, see §6.

## 6. Worked example with the real numbers

**Input.** A z-normalized sample value `r = 1.0` (one standard deviation above the window mean),
with `scale = 0.08557143`, `zero_point = 2`:
```
q = round(1.0 / 0.08557143) + 2 = round(11.686) + 2 = 14
```
The representable input range is `q ∈ [-128, 127]` → `r ∈ [-11.1, +10.7]` normalized units , 
far wider than z-normalized vibration ever needs (it lives mostly within ±5), so almost nothing
clips.

**Output.** The output is the softmax, with `scale = 0.00390625 = 1/256`, `zero_point = -128`:
```
q = round(p / (1/256)) - 128 = round(p * 256) - 128
```
so probability `p = 0.0 → q = -128`, `p = 0.5 → q = 0`, `p = 1.0 → q = 127`. The mapping is
**monotonic increasing**, which means **argmax over the int8 logits gives the same winner as argmax
over the float probabilities**, so the ESP32 skips dequantization entirely and just compares int8s:
```cpp
int best = 0; int8_t best_val = output->data.int8[0];
for (int c = 1; c < 4; ++c)
  if (output->data.int8[c] > best_val) { best_val = output->data.int8[c]; best = c; }
```
The PC and phone *do* dequantize, but only because they want a human-readable confidence number;
for the verdict alone it's unnecessary work.

## 7. Quantization-aware training (QAT): built, not needed

[qat.py](../ml/compress/qat.py) implements the alternative: instead of quantizing *after* training,
QAT inserts "fake-quant" nodes into the graph **during** training (`tfmot.quantization.keras.
quantize_model`), so the weights learn to be robust to int8 rounding before they're ever frozen. It
produces the same full-int8 `.tflite` format, so `eval.py` and the ESP32 path treat it identically.

We didn't need it: PTQ already preserved accuracy (the int8 baseline went 0.9502 → 0.9575, the esp
model sits at 0.9859). QAT is the tool you reach for *only if* PTQ on a given model drops macro-F1
more than you'll accept, typically on very small models where int8 rounding bites harder. It's left
in place for that day.

## 8. How quantization interacts with pruning

Order matters: we **prune first, then quantize** ([prune.py](../ml/compress/prune.py) →
[ptq.py](../ml/compress/ptq.py)). Pruning zeroes small-magnitude weights and fine-tunes; PTQ then
maps the surviving weights to int8. The two are complementary, pruning decides *which* weights
survive, quantization decides *how cheaply each survivor is stored*. Note (covered in the results
doc) that a dense int8 `.tflite` is the same 40.9 KB at every sparsity, because zeros still occupy a
byte, pruning's payoff is gzip-compressibility, not the raw int8 size.

## 9. Results recap

| model | macro-F1 | size | what quantization did |
|-------|----------|------|------------------------|
| baseline float32 | 0.9502 | 110.0 KB |, (reference) |
| baseline int8 | 0.9575 | 40.9 KB | 2.7× smaller, accuracy *up* (mild regularization) |
| esp scaled int8 | 0.9859 | **7.3 KB** | 15× smaller than the f32 baseline, best accuracy |

The headline: on this task int8 PTQ was **free**, and combined with the scaled architecture it
produced a 7.3 KB model that runs in integer-only math on a microcontroller while *out-performing*
the full-precision cloud model on the unseen operating condition.

## 10. Reproduce / inspect it yourself

```bash
# produce the int8 models
python -m ml.compress.ptq --in ml/results/artifacts/cnn1d_esp.keras \
                          --out ml/results/artifacts/cnn1d_esp_int8.tflite

# print the real quantization parameters (what §2 shows)
python - <<'PY'
import tensorflow as tf
it = tf.lite.Interpreter(model_path="ml/results/artifacts/cnn1d_esp_int8.tflite"); it.allocate_tensors()
i, o = it.get_input_details()[0], it.get_output_details()[0]
print("input ", i['dtype'].__name__, i['quantization'])
print("output", o['dtype'].__name__, o['quantization'])
PY
```
