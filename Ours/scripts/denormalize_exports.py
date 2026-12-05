"""Convert z-scored SR exports back to raw T2 intensity space (background = 0).

The SR pipeline z-scores every volume with per-case LR statistics, so volumes exported by
scripts/run_sr_inference.py are in normalised space. Downstream MONAI transforms normalise
again, which double-normalises SR/LR inputs while GT comes from the native file -> unfair,
catastrophic domain shift. This script recovers the exact per-case scale/offset from the
exported GT copy and the native raw T2, then rewrites every variant in raw space.

Usage:
    python scripts/denormalize_exports.py
    python scripts/denormalize_exports.py --dry-run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SRC_ROOT = PROJECT_ROOT / "outputs" / "inference" / "brats1251_exports"
DST_ROOT = PROJECT_ROOT / "outputs" / "inference" / "brats1251_exports_raw"
VARIANTS = {"baseline": "_t2_lr", "gt": "_t2_gt", "concat": "_t2_sr", "addc": "_t2_sr", "addcs": "_t2_sr"}


def load_dhw(path: Path) -> np.ndarray:
    return np.transpose(nib.load(str(path)).get_fdata(dtype=np.float32), (2, 1, 0))


def native_t2_path(case_id: str) -> Path:
    metadata = pd.read_csv(PROJECT_ROOT / "data" / "metadata" / "brats_adult_full_metadata.csv")
    row = metadata[(metadata["case_id"] == case_id) & (metadata["modality"] == "T2")].iloc[0]
    return PROJECT_ROOT / str(row["filepath"])


def recover_affine_params(case_id: str) -> tuple[float, float]:
    """Solve G = (raw - m)/s for s, m using the constant background level b = -m/s."""

    raw = load_dhw(native_t2_path(case_id))
    normalised = load_dhw(SRC_ROOT / "gt" / f"{case_id}_t2_gt.nii.gz")
    if raw.shape != normalised.shape:
        raise RuntimeError(f"{case_id}: shape mismatch raw{raw.shape} vs export{normalised.shape}")

    background = raw <= 0
    background_level = float(np.median(normalised[background])) if background.any() else 0.0
    foreground = raw > 0
    ratios = raw[foreground] / (normalised[foreground] - background_level)
    scale = float(np.median(ratios))
    offset = -background_level * scale
    return scale, offset


def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite SR exports in raw T2 intensity space.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cases = sorted(p.name.replace("_seg.nii.gz", "") for p in (SRC_ROOT / "seg").glob("*_seg.nii.gz"))
    print(f"[denorm] cases={len(cases)}", flush=True)

    for case_id in cases:
        scale, offset = recover_affine_params(case_id)
        raw = load_dhw(native_t2_path(case_id))
        reconstructed = (load_dhw(SRC_ROOT / "gt" / f"{case_id}_t2_gt.nii.gz") * scale + offset)
        foreground = raw > 0
        correlation = float(np.corrcoef(reconstructed[foreground], raw[foreground])[0, 1])
        relative_error = float(np.median(np.abs(reconstructed[foreground] - raw[foreground]) / np.maximum(raw[foreground], 1e-3)))
        print(f"[denorm] {case_id} scale={scale:.4f} offset={offset:.4f} corr={correlation:.5f} relerr={relative_error:.5f}", flush=True)
        if correlation < 0.99:
            raise RuntimeError(f"{case_id}: recovered GT does not match raw T2 (corr={correlation:.4f})")
        if args.dry_run:
            continue

        for folder, suffix in VARIANTS.items():
            source = SRC_ROOT / folder / f"{case_id}{suffix}.nii.gz"
            if not source.is_file():
                continue
            image = nib.load(str(source))
            recovered = load_dhw(source) * scale + offset
            recovered[recovered < 0.0] = 0.0
            target = DST_ROOT / folder / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(np.transpose(recovered, (2, 1, 0)), image.affine), str(target))

        seg_source = SRC_ROOT / "seg" / f"{case_id}_seg.nii.gz"
        if seg_source.is_file():
            seg = nib.load(str(seg_source))
            (DST_ROOT / "seg").mkdir(parents=True, exist_ok=True)
            nib.save(seg, str(DST_ROOT / "seg" / seg_source.name))

    print(f"[denorm] written -> {DST_ROOT}", flush=True)


if __name__ == "__main__":
    main()
