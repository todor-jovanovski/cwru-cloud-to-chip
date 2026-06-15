"""Download the curated CWRU recordings into data/raw/.

Idempotent: files already present (with non-trivial size) are skipped, so re-running only
fetches what's missing. Each file is validated as a readable .mat containing the expected
drive-end variable before being considered done.

    python -m ml.data.download              # fetch everything in the manifest
    python -m ml.data.download --check      # just verify what's on disk, download nothing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests
from scipy.io import loadmat
from tqdm import tqdm

from ml.data.cwru_manifest import RECORDINGS, Recording

RAW_DIR = Path("data/raw")
_MIN_BYTES = 100_000  # a real CWRU .mat is megabytes; anything smaller is a failed download


def _is_valid(path: Path, rec: Recording) -> bool:
    if not path.exists() or path.stat().st_size < _MIN_BYTES:
        return False
    try:
        mat = loadmat(path, variable_names=[rec.de_var])
        return rec.de_var in mat and mat[rec.de_var].size > 0
    except Exception:
        return False


def _download_one(rec: Recording, dest: Path) -> None:
    with requests.get(rec.url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=f"{rec.filename} ({rec.label})",
            leave=False,
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 16):
                f.write(chunk)
                bar.update(len(chunk))
        tmp.replace(dest)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify on-disk files only")
    args = ap.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ok, missing, failed = [], [], []

    for rec in RECORDINGS:
        dest = RAW_DIR / rec.filename
        if _is_valid(dest, rec):
            ok.append(rec)
            continue
        if args.check:
            missing.append(rec)
            continue
        try:
            _download_one(rec, dest)
            if _is_valid(dest, rec):
                ok.append(rec)
            else:
                failed.append(rec)
        except Exception as e:  # noqa: BLE001 - report and continue
            print(f"  ! {rec.filename}: {type(e).__name__}: {e}", file=sys.stderr)
            failed.append(rec)

    print(f"\nvalid on disk: {len(ok)}/{len(RECORDINGS)}")
    if args.check and missing:
        print(f"missing/invalid: {[r.file_id for r in missing]}")
    if failed:
        print(f"FAILED: {[r.file_id for r in failed]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
