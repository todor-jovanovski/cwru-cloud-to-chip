# Tier 3 Runbook: flash the ESP32 and fill the on-chip numbers (macOS)

A zero-to-results guide: from a fresh Mac with nothing installed to a serial log printing on-chip
**accuracy, latency, and SRAM usage**, recorded into the results table. Written for macOS (your
platform); Linux/Windows notes are flagged inline.

> **What you'll have at the end:** the Tier-3 latency cell filled with a real on-chip number, and a
> verified claim that the 7.3 KB int8 model runs on a classic ESP32. This is the step that turns the
> project from "deployment-ready" into "deployed."

---

## 0. What you need

- An **ESP32 dev board** (classic ESP32, e.g. ESP32-DevKitC / WROOM-32).
- A **USB cable that carries data**: not a charge-only cable. This trips people up; if the board
  never appears as a serial port, suspect the cable first.
- ~2 GB disk and 30–40 min for the one-time ESP-IDF install.

You do **not** need Python or the trained models for this: the model and test windows are already
committed as C arrays (`main/model_data.cc`, `main/test_data.cc`). Regenerating them is only needed
if you retrain (see §6).

---

## 1. Install ESP-IDF (one time, ~30 min)

ESP-IDF is Espressif's official SDK; the firmware targets **IDF ≥ 5.1**. Install the toolchain:

```bash
# 1. system prerequisites (Homebrew)
brew install cmake ninja dfu-util python3

# 2. get ESP-IDF v5.1 (a stable release this firmware is pinned against)
mkdir -p ~/esp && cd ~/esp
git clone -b v5.1.4 --recursive https://github.com/espressif/esp-idf.git
cd ~/esp/esp-idf
./install.sh esp32          # downloads the xtensa toolchain for the ESP32 target
```

> **Linux:** identical, plus add yourself to the serial group: `sudo usermod -a -G dialout $USER`
> (log out/in). **Windows:** use the [ESP-IDF Installer](https://dl.espressif.com/dl/esp-idf/) and
> run commands in the "ESP-IDF PowerShell".

### Activate IDF in your shell (every new terminal)

```bash
. ~/esp/esp-idf/export.sh
```

This puts `idf.py` on your PATH and sets `IDF_PATH` (which the project's top-level `CMakeLists.txt`
reads). Verify:

```bash
idf.py --version          # should print something like: ESP-IDF v5.1.4
```

> Tip: add an alias to `~/.zshrc` so you don't retype it: `alias getidf='. ~/esp/esp-idf/export.sh'`.

---

## 2. Identify the serial port

Plug the ESP32 into USB, then find which device it is:

```bash
ls /dev/cu.*
```

Look for a **new** entry that appears only when the board is connected, typically:

- `/dev/cu.usbserial-XXXX` or `/dev/cu.SLAB_USBtoUART`: boards with a **CP210x** USB chip
- `/dev/cu.wchusbserial-XXXX`: boards with a **CH340** USB chip

A reliable way to be sure which one is the board:

```bash
ls /dev/cu.* > /tmp/before.txt          # with board UNPLUGGED
# ...plug the board in...
ls /dev/cu.* | diff /tmp/before.txt -    # the added line is your port
```

Use `/dev/cu.*` (not `/dev/tty.*`) on macOS for flashing. Ignore the always-present
`/dev/cu.Bluetooth-Incoming-Port` and `/dev/cu.debug-console`.

### If no new port appears: install the USB-UART driver

macOS may lack the driver for your board's USB chip:

- **CP210x:** [Silicon Labs VCP driver](https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers)
- **CH340/CH341:** [WCH driver](https://www.wch-ic.com/downloads/CH34XSER_MAC_ZIP.html)

After installing, you may need to allow the kernel extension in **System Settings → Privacy &
Security**, then replug.

---

## 3. Build the firmware

```bash
. ~/esp/esp-idf/export.sh                       # if not already active in this shell
cd firmware/esp32-cwru                          # from the repository root

idf.py set-target esp32                          # selects the classic ESP32 (matches sdkconfig.defaults)
idf.py reconfigure                               # fetches the esp-tflite-micro managed component
idf.py build
```

- `set-target esp32` reads `sdkconfig.defaults` (CPU 240 MHz, 8 KB main-task stack).
- `reconfigure` triggers the IDF Component Manager to download **esp-tflite-micro** (declared in
  `main/idf_component.yml`) into `managed_components/`, this needs internet and runs once.
- `build` compiles everything, including the model byte array, into a flashable image.

The first build is slow (it compiles all of TFLite-Micro). Subsequent builds are fast.

---

## 4. Flash and watch it run

```bash
idf.py -p /dev/cu.usbserial-XXXX flash monitor    # use YOUR port from step 2
```

This flashes the image and immediately opens the serial monitor. **Exit the monitor with `Ctrl-]`**
(that's Control + right-bracket).

> If flashing stalls at *"Connecting……"*, hold the board's **BOOT** button while it connects (some
> boards don't auto-enter download mode), or lower the baud: `idf.py -p PORT -b 115200 flash`.

### What you should see

```
cwru: model loaded | arena used: ~22000 / 40960 bytes
cwru: input bytes: 2048 | window len: 2048 | windows: 40
cwru: win  0: pred=normal     true=normal     OK  (NNNN us)
cwru: win  1: pred=inner_race  true=inner_race OK  (NNNN us)
...
cwru: ================ TIER 3 RESULTS ================
cwru: on-chip accuracy : 40/40 = 1.0000        # may be <1.0; should be ~0.99
cwru: latency (mean)   : X.XXX ms/window        # <-- THIS is your Tier-3 latency
cwru: model size       : 7512 bytes
cwru: arena used       : ~22000 bytes           # the SRAM-fit proof
cwru: ===============================================
```

Three numbers matter:

1. **on-chip accuracy**: should match the PC int8 reference (~0.986). Per-class it may read 40/40
   on this balanced 40-window subset; that's expected for an easy benchmark. If it's wildly off
   (e.g. everything predicts one class), that's a preprocessing/quantization mismatch, see §7.
2. **latency (mean)**: the median/mean ms per window, measured on-chip with `esp_timer`. **This is
   the number you record.**
3. **arena used**: peak activation memory. On a ~320 KB-SRAM ESP32 this ~22 KB is a tiny fraction,
   which is the whole point of the scaled architecture.

---

## 5. Record the result into the table

The table is regenerated from `metrics.csv`, but the on-device latency is measured by hand here, so
append a Tier-3 **device** row (don't overwrite the PC reference row, keep both):

```bash
# from the repository root; replace X.XXX with the measured "latency (mean)" from the serial log
echo '3,ESP32 (on-chip),esp scaled int8,0.9859,7.3,X.XXX,on-chip @240MHz; measured via esp_timer' \
  >> ml/results/metrics.csv
```

Then refresh the headline in [`docs/results-table.md`](results-table.md): put the measured latency in
the Tier-3 row where it currently says *run on device*. (Accuracy/size stay as-is, they
come from the PC int8 reference and the on-chip run should confirm them.)

> Keep the `where` column honest: `ESP32 (on-chip)` for this row vs `PC (int8 TFLite ref)` for the
> reference row, so anyone reading `metrics.csv` can tell measured-on-silicon from PC-simulated.

---

## 6. (Only if you retrained) regenerate the C arrays

The committed arrays match the current `cnn1d_esp_int8.tflite`. If you retrain or recompress, refresh
them before building (needs the Python venv active):

```bash
python -m ml.compress.to_tflite --to-c-array \
    --in ml/results/artifacts/cnn1d_esp_int8.tflite \
    --out firmware/esp32-cwru/main/model_data.cc
python -m ml.export_test_data --out firmware/esp32-cwru/main/test_data.cc
```

If you change the architecture and `idf.py flash` then logs `AllocateTensors() failed`, the new model
needs a bigger arena, raise `kArenaSize` in `main/main.cc` and rebuild.

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| No `/dev/cu.*` appears on plug-in | Charge-only cable, or missing USB-UART driver (§2). Try another cable first. |
| `idf.py: command not found` | You didn't run `. ~/esp/esp-idf/export.sh` in this shell. |
| `reconfigure` fails downloading components | No internet, or a proxy. The Component Manager needs to reach the ESP registry once. |
| Stuck on `Connecting....` | Hold **BOOT** during connect; or `-b 115200`; or wrong port. |
| `A fatal error occurred: Could not open /dev/cu...` | Another program holds the port (close any open `idf.py monitor`/Arduino IDE), or permissions. |
| `AllocateTensors() failed` | Model grew; raise `kArenaSize` in `main.cc`. |
| Accuracy near chance / all one class | Preprocessing mismatch. The exported windows are pre-quantized with the model's input scale/zero-point; confirm `model_data.cc` and `test_data.cc` were generated from the **same** `.tflite`. See [`quantization.md`](quantization.md) §5–6. |
| Brownout resets / random reboots | Underpowered USB port or cable; use a powered hub or a different port. |

---

## 8. The live phone↔chip demo (current status, honest)

This runbook gets you the **measured Tier-3 numbers over serial**, which is the table deliverable.
The *live* demo (ESP streams windows to the phone, or notifies a verdict over BLE) needs a **BLE GATT
server added to the firmware**; the standalone measurement firmware here doesn't open one yet. The
wire format is fully specified in [`../mobile/android/BLE_PROTOCOL.md`](../mobile/android/BLE_PROTOCOL.md),
and the matching Android client (`BleWindowClient`) is already built, so closing the loop is a
firmware addition (a GATT service + notify in `app_main`), not new protocol design. For the phone-side
Tier-2 numbers, see [`../mobile/android/README.md`](../mobile/android/README.md).

---

## Quick reference (after the one-time install)

```bash
. ~/esp/esp-idf/export.sh
cd firmware/esp32-cwru
idf.py set-target esp32        # first time only
idf.py -p /dev/cu.usbserial-XXXX flash monitor   # build+flash+watch;  Ctrl-] to exit
```
