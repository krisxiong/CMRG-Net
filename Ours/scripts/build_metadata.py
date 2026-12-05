"""Rebuild the BraTS metadata table from a raw cohort directory.

The bundled CSV only covered a 1001-case subset; the raw directory holds 1251 cases.
This scans every case folder, reads NIfTI headers (spacing / slice thickness / gap),
and writes a metadata table with the same columns the training pipeline expects.

The raw cohort directory must live under ``Ours/data/raw/`` because ``filepath`` is
stored relative to the Ours root.

Usage:
    python scripts/build_metadata.py
    python scripts/build_metadata.py --dry-run
    python scripts/build_metadata.py \
        --raw-root data/raw/2023MEN_Train \
        --output data/metadata/brats_men_metadata.csv \
        --stats-output data/metadata/brats_men_stats.json \
        --dataset-key brats_men --center brats2023_men
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "2023GLI_Train"
OUTPUT_CSV = PROJECT_ROOT / "data" / "metadata" / "brats_adult_full_metadata.csv"
OUTPUT_STATS = PROJECT_ROOT / "data" / "metadata" / "brats_adult_full_stats.json"

MODALITY_FILES = {
    "T1N": "t1n",
    "T1CE": "t1c",
    "T2": "t2w",
    "FLAIR": "t2f",
}
COLUMNS = [
    "case_id", "dataset", "center_id", "subject_id", "modality", "filepath", "seg_path",
    "spacing_x", "spacing_y", "spacing_z", "thickness", "has_gap", "orientation",
    "is_hr_reference", "patient_group", "notes", "split",
]


def header_geometry(path: Path) -> dict[str, float | str]:
    image = nib.load(str(path))
    zooms = image.header.get_zooms()[:3]
    orientation = "".join(nib.aff2axcodes(image.affine))
    spacing_x, spacing_y, spacing_z = (float(value) for value in zooms)
    inplane = min(spacing_x, spacing_y)
    return {
        "spacing_x": round(spacing_x, 4),
        "spacing_y": round(spacing_y, 4),
        "spacing_z": round(spacing_z, 4),
        "thickness": round(spacing_z, 4),
        "has_gap": int(spacing_z > 1.5 * inplane),
        "orientation": orientation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild BraTS adult metadata CSV from raw NIfTI files.")
    parser.add_argument("--raw-root", default=str(RAW_ROOT))
    parser.add_argument("--output", default=str(OUTPUT_CSV))
    parser.add_argument("--stats-output", default=str(OUTPUT_STATS))
    parser.add_argument("--dataset-key", default="brats_adult", help="Value written to the metadata 'dataset' column.")
    parser.add_argument("--center", default="brats2023_gli", help="Value written to 'center_id'.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    if not raw_root.is_absolute():
        raw_root = (PROJECT_ROOT / raw_root).resolve()
    case_dirs = sorted(path for path in raw_root.iterdir() if path.is_dir())
    rows: list[dict[str, object]] = []
    incomplete: list[str] = []
    missing_seg: list[str] = []

    for case_dir in case_dirs:
        case_id = case_dir.name
        seg_path = case_dir / f"{case_id}-seg.nii.gz"
        if not seg_path.is_file():
            missing_seg.append(case_id)
        for modality, suffix in MODALITY_FILES.items():
            image_path = case_dir / f"{case_id}-{suffix}.nii.gz"
            if not image_path.is_file():
                incomplete.append(f"{case_id}:{modality}")
                continue
            geometry = header_geometry(image_path)
            rows.append({
                "case_id": case_id,
                "dataset": args.dataset_key,
                "center_id": args.center,
                "subject_id": case_id,
                "modality": modality,
                "filepath": image_path.relative_to(PROJECT_ROOT).as_posix(),
                "seg_path": seg_path.relative_to(PROJECT_ROOT).as_posix(),
                "spacing_x": geometry["spacing_x"],
                "spacing_y": geometry["spacing_y"],
                "spacing_z": geometry["spacing_z"],
                "thickness": geometry["thickness"],
                "has_gap": geometry["has_gap"],
                "orientation": geometry["orientation"],
                "is_hr_reference": 1,
                "patient_group": "adult",
                "notes": "",
                "split": "train",
            })

    if missing_seg:
        raise SystemExit(f"{len(missing_seg)} cases have no segmentation file, first: {missing_seg[:5]}")
    if incomplete:
        raise SystemExit(f"{len(incomplete)} modality files are missing, first: {incomplete[:5]}")

    cases = {row["case_id"] for row in rows}
    print(f"cases={len(cases)} rows={len(rows)} raw_dirs={len(case_dirs)}")
    if args.dry_run:
        return

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    keys = ["spacing_x", "spacing_y", "spacing_z", "thickness", "has_gap"]
    values = np.array([[float(row[key]) for key in keys] for row in rows])
    std = values.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    stats = {"keys": keys, "mean": values.mean(axis=0).round(6).tolist(), "std": np.round(std, 6).tolist()}
    Path(args.stats_output).write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"written -> {output_path}")
    print(f"stats   -> {args.stats_output}")


if __name__ == "__main__":
    main()
