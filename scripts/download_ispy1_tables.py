#!/usr/bin/env python3
"""Download I-SPY1 *tables only* (clinical + radiomics). No DICOM/NIfTI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "imaging" / "ispy1" / "raw"

URLS = {
    "I-SPY-1-All-Patient-Clinical-and-Outcome-Data.xlsx": (
        "https://www.cancerimagingarchive.net/wp-content/uploads/"
        "I-SPY-1-All-Patient-Clinical-and-Outcome-Data.xlsx"
    ),
    "ISPY_DataPaper_features.xlsx": (
        "https://wiki.cancerimagingarchive.net/download/attachments/101942541/"
        "ISPY_DataPaper_features.xlsx?api=v2"
    ),
}


def _curl(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-L", "--fail", "--retry", "3", "-o", str(dest), url]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    for name, url in URLS.items():
        dest = OUT / name
        if dest.exists() and dest.stat().st_size > 1000:
            print(f"exists: {dest}")
            continue
        _curl(url, dest)
        print(f"wrote {dest} ({dest.stat().st_size} bytes)")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)
