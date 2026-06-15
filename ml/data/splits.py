"""Build and FREEZE the train/val/test split: the credibility core of the whole project.

The #1 way bearing-fault accuracy gets silently inflated is splitting *windows* randomly: two
windows a few hundred samples apart from the same recording end up in both train and test, so
the model "generalizes" to slices it has effectively already seen. We forbid that.

**Our rule: split by motor load (operating condition).** Each .mat file is one recording at one
load (0..3 hp). We assign WHOLE recordings to splits, grouped by load:

    train = loads {0, 1} hp      val = load {2} hp      test = load {3} hp

So every window in test comes from a recording (and an operating condition) the model never
trained on. This is strictly stronger than "split by recording", and it's the honest setup for
claiming the model generalizes across operating conditions.

The result is written to data/processed/split_manifest.json and treated as FROZEN: training and
compression read it, but the test recordings are not evaluated until final eval. Re-running this
script regenerates the same deterministic manifest (it's a pure function of the curated list).

    python -m ml.data.splits            # write the manifest
    python -m ml.data.splits --print    # show it without rewriting
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ml.data.cwru_manifest import CLASSES, RECORDINGS, SAMPLING_RATE_HZ
from ml.data.windowing import EVAL_STRIDE, TRAIN_STRIDE, WINDOW_LEN

MANIFEST_PATH = Path("data/processed/split_manifest.json")

# Which motor loads define each split. Splitting on load => test is an unseen operating condition.
SPLIT_BY_LOAD = {
    "train": [0, 1],
    "val": [2],
    "test": [3],
}


def build_manifest() -> dict:
    load_to_split = {load: split for split, loads in SPLIT_BY_LOAD.items() for load in loads}

    splits: dict[str, list[dict]] = defaultdict(list)
    for rec in RECORDINGS:
        split = load_to_split[rec.load_hp]
        splits[split].append(
            {
                "file_id": rec.file_id,
                "label": rec.label,
                "fault_diameter_in": rec.fault_diameter_in,
                "load_hp": rec.load_hp,
                "rpm": rec.rpm,
            }
        )

    return {
        "description": "Frozen leak-proof split. Whole recordings assigned by motor load; "
        "test is an operating condition unseen in training.",
        "split_strategy": "by_operating_condition(load_hp)",
        "split_by_load": SPLIT_BY_LOAD,
        "classes": list(CLASSES),
        "sampling_rate_hz": SAMPLING_RATE_HZ,
        "window_len": WINDOW_LEN,
        "train_stride": TRAIN_STRIDE,
        "eval_stride": EVAL_STRIDE,
        "splits": dict(splits),
    }


def assert_no_recording_overlap(manifest: dict) -> None:
    """Hard gate: a file_id must appear in exactly one split."""
    seen: dict[int, str] = {}
    for split, recs in manifest["splits"].items():
        for r in recs:
            fid = r["file_id"]
            if fid in seen:
                raise AssertionError(
                    f"LEAK: file_id {fid} in both '{seen[fid]}' and '{split}'"
                )
            seen[fid] = split
    # Every split must contain every class, or the metrics aren't comparable.
    for split, recs in manifest["splits"].items():
        present = {r["label"] for r in recs}
        missing = set(manifest["classes"]) - present
        if missing:
            raise AssertionError(f"split '{split}' missing classes: {sorted(missing)}")


def print_summary(manifest: dict) -> None:
    print(manifest["description"])
    print(f"strategy: {manifest['split_strategy']}  | loads {manifest['split_by_load']}")
    for split in ("train", "val", "test"):
        recs = manifest["splits"][split]
        by_class = Counter(r["label"] for r in recs)
        loads = sorted({r["load_hp"] for r in recs})
        print(f"  {split:5s}: {len(recs):2d} recordings | loads {loads} | "
              + " ".join(f"{c}={by_class[c]}" for c in manifest["classes"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--print", action="store_true", dest="print_only",
                    help="print existing manifest without rewriting")
    args = ap.parse_args(argv)

    if args.print_only and MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text())
    else:
        manifest = build_manifest()

    assert_no_recording_overlap(manifest)

    if not args.print_only:
        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
        print(f"wrote {MANIFEST_PATH}")

    print_summary(manifest)
    print("\nOK: no recording overlap across splits; all classes present in every split.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
