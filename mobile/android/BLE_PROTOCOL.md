# BLE protocol: ESP32 ⇄ phone

A deliberately tiny GATT service. Two usage modes share it:

* **Tier-2 mode (phone classifies):** the ESP32 streams *raw windows*; the phone runs the model.
* **Integrated mode (chip classifies):** the ESP32 runs the model and notifies only the *verdict*;
  the phone just displays it (raw vibration never leaves the chip).

## Service & characteristics

```
Service UUID                         6e400001-b5a3-f393-e0a9-e50e24dcca9e   (Nordic UART base)
  Window  characteristic (NOTIFY)    6e400003-b5a3-f393-e0a9-e50e24dcca9e   ESP -> phone, raw window
  Verdict characteristic (NOTIFY)    6e400004-b5a3-f393-e0a9-e50e24dcca9e   ESP -> phone, class verdict
  Control characteristic (WRITE)     6e400002-b5a3-f393-e0a9-e50e24dcca9e   phone -> ESP, commands
```

## Window framing (Tier-2 mode)

A window is 2048 samples sent as **int16 little-endian** (4096 bytes), chunked across notifications
because the BLE MTU is small. Framing:

* **First packet of a window:** 4-byte header: `uint16 seq`, `uint16 total_samples (=2048)`, then
  payload samples.
* **Subsequent packets:** payload samples only, in order, until `total_samples` are received.
* The phone reassembles 2048 int16 samples, converts to float, and calls `TfLiteClassifier`.

The phone applies per-window z-normalization itself (so the ESP sends raw counts; preprocessing
stays identical to training). On the chip, sending int16 keeps the stream half the size of float32
with no meaningful precision loss for normalization.

## Verdict framing (integrated mode)

One notification, 2 bytes: `uint8 class_index (0..3)`, `uint8 confidence_q8` (confidence × 255).
Class index maps to `["normal","inner_race","outer_race","ball"]`.

## Control commands (phone → ESP)

| Byte | Command | Effect |
|------|---------|--------|
| 0x01 | STREAM_WINDOWS | ESP replays its stored test windows over the Window characteristic |
| 0x02 | RUN_ON_CHIP    | ESP classifies on-chip, notifies via the Verdict characteristic |
| 0x00 | STOP           | stop streaming |

This keeps one firmware image able to demo both tiers.
