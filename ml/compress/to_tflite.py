"""Plain TFLite conversion and the Tier-3 model -> C array emitter for the ESP32 firmware.

Two jobs:
* ``convert_float``: Keras -> float32 .tflite (used for the Tier-1/2 float reference, not int8).
* ``to_c_array``   : wrap a .tflite as a C source/header so it can be compiled into the ESP32
  firmware (TFLite-Micro reads the model from a flash-resident byte array). Equivalent to
  ``xxd -i`` but emits a clean, aligned array with a length constant.

    python -m ml.compress.to_tflite --to-c-array \
        --in ml/results/artifacts/cnn1d_esp_int8.tflite \
        --out firmware/esp32-cwru/main/model_data.cc
"""

from __future__ import annotations

import argparse
from pathlib import Path


def convert_float(keras_path: str, out_path: str) -> Path:
    import tensorflow as tf

    model = tf.keras.models.load_model(keras_path)
    tflite = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(tflite)
    print(f"wrote {out}  ({len(tflite) / 1024:.1f} KB float32)")
    return out


def to_c_array(tflite_path: str, out_path: str, var_name: str = "g_model") -> Path:
    """Emit a .cc with `const unsigned char <var>[]` + `const int <var>_len`, 16-byte aligned."""
    data = Path(tflite_path).read_bytes()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"// Auto-generated from {Path(tflite_path).name} by ml/compress/to_tflite.py",
        "// TFLite-Micro reads the model from this flash-resident byte array.",
        '#include "model_data.h"',
        "",
        f"alignas(16) const unsigned char {var_name}[] = {{",
    ]
    for i in range(0, len(data), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i:i + 12])
        lines.append(f"  {chunk},")
    lines.append("};")
    lines.append(f"const unsigned int {var_name}_len = {len(data)};")
    out.write_text("\n".join(lines) + "\n")

    header = out.with_suffix(".h")
    guard = header.name.upper().replace(".", "_")
    header.write_text(
        f"#ifndef {guard}\n#define {guard}\n\n"
        f"extern const unsigned char {var_name}[];\n"
        f"extern const unsigned int {var_name}_len;\n\n"
        f"#endif  // {guard}\n"
    )
    print(f"wrote {out} and {header}  (model {len(data)} bytes)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", required=True, help=".keras (float convert) or .tflite (c-array)")
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--to-c-array", action="store_true", help="emit a C array from a .tflite")
    ap.add_argument("--var-name", default="g_model")
    args = ap.parse_args(argv)

    if args.to_c_array:
        to_c_array(args.src, args.dst, args.var_name)
    else:
        convert_float(args.src, args.dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
