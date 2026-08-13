#!/usr/bin/env python3
"""Export BUS/MRI images to a feature table. Never trains on pixels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from srr.imaging import aggregate_patient_mean, export_directory


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images_dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["handcrafted", "frozen"], default="handcrafted")
    p.add_argument("--id_from", choices=["stem", "parent_stem"], default="stem")
    p.add_argument("--backbone", default="efficientnet_b0")
    p.add_argument("--size", type=int, default=None)
    p.add_argument("--patient_mean", action="store_true", help="collapse views/slices per id")
    args = p.parse_args()

    frame = export_directory(
        args.images_dir,
        mode=args.mode,
        id_from=args.id_from,
        backbone=args.backbone,
        size=args.size,
    )
    if args.patient_mean:
        frame = aggregate_patient_mean(frame)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    img_cols = [c for c in frame.columns if c not in {"patient_id", "image_path"}]
    print(f"wrote {args.out}  rows={len(frame)}  features={len(img_cols)}  mode={args.mode}")


if __name__ == "__main__":
    main()
