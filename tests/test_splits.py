"""Tests for the split logic: the one thing this project's numbers rest on.

Every accuracy figure in the results table is only meaningful if no window from a test recording
was seen during training. That guarantee is enforced by `assert_no_recording_overlap`, which runs
on every load; these tests check that the guard actually fires, and that the real frozen split
satisfies it. A leak here would silently inflate every number in the project, which is precisely
the failure mode that makes bearing-fault results untrustworthy in the literature.

`build_manifest()` reads the static RECORDINGS table rather than the downloaded `.mat` files, so
this suite runs without the dataset present.
"""

from __future__ import annotations

import pytest

from ml.data.cwru_manifest import CLASSES
from ml.data.splits import SPLIT_BY_LOAD, assert_no_recording_overlap, build_manifest


def test_real_split_has_no_recording_overlap() -> None:
    assert_no_recording_overlap(build_manifest())


def test_split_loads_are_disjoint() -> None:
    """The whole leak-proofing reduces to this: no motor load feeds two splits."""
    seen: dict[int, str] = {}
    for split, loads in SPLIT_BY_LOAD.items():
        for load in loads:
            assert load not in seen, f"load {load} in both {seen[load]!r} and {split!r}"
            seen[load] = split


def test_test_set_is_an_unseen_operating_condition() -> None:
    """The generalization claim: nothing at a test load was ever trained or validated on."""
    trained_on = set(SPLIT_BY_LOAD["train"]) | set(SPLIT_BY_LOAD["val"])
    assert not (set(SPLIT_BY_LOAD["test"]) & trained_on)


def test_every_split_covers_every_class() -> None:
    """Missing a class in any split would make the macro-F1 columns incomparable."""
    manifest = build_manifest()
    for split, records in manifest["splits"].items():
        assert {r["label"] for r in records} == set(CLASSES), f"{split} does not cover all classes"


def test_overlapping_recording_is_rejected() -> None:
    manifest = build_manifest()
    leaked = dict(manifest["splits"]["train"][0])
    manifest["splits"]["test"] = manifest["splits"]["test"] + [leaked]

    with pytest.raises(AssertionError, match="LEAK"):
        assert_no_recording_overlap(manifest)


def test_missing_class_is_rejected() -> None:
    manifest = build_manifest()
    dropped = manifest["splits"]["test"][0]["label"]
    manifest["splits"]["test"] = [
        r for r in manifest["splits"]["test"] if r["label"] != dropped
    ]

    with pytest.raises(AssertionError, match="missing classes"):
        assert_no_recording_overlap(manifest)
