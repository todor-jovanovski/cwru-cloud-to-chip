# Tier 2: Android on-device inference (TFLite)

The phone runs the int8 model locally. Two things it does:

1. **On-device eval**: classify the bundled full held-out test split on the phone and report
   macro-F1 + median latency. These are the **Tier-2 numbers** for the results table, measured on
   real hardware with the same model the PC `eval.py` scored.
2. **Live BLE demo**: the ESP32 streams raw vibration windows over BLE; the phone classifies each
   locally (no backend). Alternatively the ESP classifies on-chip and notifies just the verdict.

## Project shape

```
app/src/main/
  AndroidManifest.xml                      BLE permissions
  assets/
    cwru_esp_int8.tflite                   the model (generated; see below)
    cwru_test.bin                          full test split for on-device eval (generated)
  java/com/cwru/bearing/
    TfLiteClassifier.kt                    int8 inference + matching z-normalization/quantization
    OnDeviceEval.kt                        Tier-2 measurement (macro-F1 + latency)
    BleWindowClient.kt                     Nordic BLE client (window reassembly + verdicts)
    MainActivity.kt                        minimal UI wiring it together
BLE_PROTOCOL.md                            the GATT spec shared with the firmware
```

## Generate the assets (not committed: they're build artifacts)

```bash
# from the repo root, with the venv active
python -m ml.export_test_data --android-bin mobile/android/app/src/main/assets/cwru_test.bin
cp ml/results/artifacts/cnn1d_esp_int8.tflite mobile/android/app/src/main/assets/cwru_esp_int8.tflite
```

> The Tier-2 table number uses the **same scaled int8 model as Tier 3** so the phone and chip are
> directly comparable. To instead deploy the larger `baseline int8` (pruned) model, copy that
> `.tflite` in and update the asset name in `TfLiteClassifier`.

## Build & run

Open `mobile/android` in Android Studio (Giraffe+), let Gradle sync, run on a device (BLE needs a
physical phone). Tap **Run on-device eval** to print the Tier-2 macro-F1 and latency in the log;
copy the latency into `ml/results/metrics.csv` as the Tier-2 device row.

## Notes / honest limitations

* **BLE scanning/permission UX is intentionally minimal** in `MainActivity`: the focus is the
  inference path and the measurement. A production app would add a scan/permission-request flow
  (Android 12+ `BLUETOOTH_SCAN`/`BLUETOOTH_CONNECT`). The `BleWindowClient` itself is complete:
  it reassembles windows per `BLE_PROTOCOL.md` and hands them to the classifier.
* On-device latency is single-threaded-ish (interpreter set to 2 threads); the median over the
  full test set is the honest number to report.
