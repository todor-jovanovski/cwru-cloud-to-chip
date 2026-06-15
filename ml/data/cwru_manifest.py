"""Curated manifest of the CWRU bearing-fault recordings we use.

This is the "understand the file structure" deliverable. The Case Western Reserve University
Bearing Data Center publishes raw vibration time-series as MATLAB ``.mat`` files. We use the
widely-benchmarked **12 kHz Drive-End** subset plus the normal baseline:

    4 classes  x  3 fault severities  x  4 motor loads  =  40 recordings

Each ``.mat`` file is ONE recording at a fixed operating condition (motor load / RPM). Inside,
the drive-end accelerometer channel is stored under a variable named ``X<id>_DE_time`` (there
are also ``_FE_time`` fan-end and ``_BA_time`` base channels we ignore for the baseline).

Classes (the labels we predict):
    normal       healthy bearing
    inner_race   inner-race fault
    outer_race   outer-race fault (centered @ 6 o'clock load zone)
    ball         rolling-element (ball) fault

Splitting (see splits.py): because each file is a distinct recording, assigning whole files to
train/val/test guarantees no window leaks across the boundary. We go one step stronger and split
by *motor load* (operating condition), so the test set is an OPERATING CONDITION THE MODEL NEVER
SAW IN TRAINING, the most honest generalization claim for bearing-fault work.

File-number mapping below is the canonical 12 kHz Drive-End set used throughout the literature.
"""

from __future__ import annotations

from dataclasses import dataclass

# CWRU hosts each file at this pattern (file id is the numeric stem of the .mat file).
CWRU_URL = "https://engineering.case.edu/sites/default/files/{file_id}.mat"

# Class label set (index order is the model's output order).
CLASSES = ("normal", "inner_race", "outer_race", "ball")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

SAMPLING_RATE_HZ = 12_000  # 12 kHz drive-end subset

# Approximate shaft speed per motor load (used only as metadata / sanity checks).
LOAD_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}


@dataclass(frozen=True)
class Recording:
    file_id: int          # numeric stem, also the .mat filename
    label: str            # one of CLASSES
    fault_diameter_in: float  # 0.0 for normal; 0.007/0.014/0.021 for faults
    load_hp: int          # motor load 0..3 (this is the operating condition we split on)

    @property
    def rpm(self) -> int:
        return LOAD_RPM[self.load_hp]

    @property
    def url(self) -> str:
        return CWRU_URL.format(file_id=self.file_id)

    @property
    def filename(self) -> str:
        return f"{self.file_id}.mat"

    @property
    def de_var(self) -> str:
        # Drive-end accelerometer variable name inside the .mat, zero-padded to 3 digits.
        return f"X{self.file_id:03d}_DE_time"


def _block(file_ids, label, diameter):
    """file_ids are ordered by load 0,1,2,3 hp."""
    return [Recording(fid, label, diameter, load) for load, fid in enumerate(file_ids)]


# --- The canonical 12 kHz Drive-End file numbers -------------------------------------------
RECORDINGS: list[Recording] = [
    # Normal baseline (no fault), loads 0..3 hp
    *_block([97, 98, 99, 100], "normal", 0.000),

    # Inner-race faults at three severities
    *_block([105, 106, 107, 108], "inner_race", 0.007),
    *_block([169, 170, 171, 172], "inner_race", 0.014),
    *_block([209, 210, 211, 212], "inner_race", 0.021),

    # Ball (rolling element) faults
    *_block([118, 119, 120, 121], "ball", 0.007),
    *_block([185, 186, 187, 188], "ball", 0.014),
    *_block([222, 223, 224, 225], "ball", 0.021),

    # Outer-race faults, centered @ 6:00 (load zone)
    *_block([130, 131, 132, 133], "outer_race", 0.007),
    *_block([197, 198, 199, 200], "outer_race", 0.014),
    *_block([234, 235, 236, 237], "outer_race", 0.021),
]


def recording_by_file_id(file_id: int) -> Recording:
    for r in RECORDINGS:
        if r.file_id == file_id:
            return r
    raise KeyError(f"No recording with file_id={file_id}")


if __name__ == "__main__":
    # Quick self-report of the manifest.
    from collections import Counter

    print(f"{len(RECORDINGS)} recordings | sampling {SAMPLING_RATE_HZ} Hz | classes {CLASSES}")
    by_class = Counter(r.label for r in RECORDINGS)
    by_load = Counter(r.load_hp for r in RECORDINGS)
    print("per class:", dict(by_class))
    print("per load :", dict(by_load))
