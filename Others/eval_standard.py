"""Standard (literature-style) fidelity metrics for every SR variant.

Protocol (the one used by the reference-guided SR papers):
  * each case is evaluated on the whole 3D volume,
  * ground truth and prediction share one intensity mapping (per-case min-max to
    [0, 1] using robust 0.5/99.5 percentiles of the GT), so PSNR uses MAX=1,
  * PSNR is reported on the whole volume and inside the brain support (GT>0),
  * SSIM is computed slice-by-slice (2D, win_size=7) for the axial / coronal /
    sagittal directions over slices that contain brain, then averaged.

Usage:
    python eval_standard.py --variants lr addcs edsr minet dcamsr mccdic sanet a2cdic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from _shared.dataset import load_split  # noqa: E402

EXPORTS = PROJECT_ROOT.parent / "Ours" / "outputs" / "inference" / "brats1251_exports"


def load(path: Path) -> np.ndarray:
    return np.transpose(nib.load(str(path)).get_fdata(dtype=np.float32), (2, 1, 0))


def variant_path(case: str, variant: str) -> Path:
    if variant == "lr":
        return EXPORTS / "baseline" / f"{case}_t2_lr.nii.gz"
    return EXPORTS / variant / f"{case}_t2_sr.nii.gz"


def psnr(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is None:
        error = float(np.mean((pred - target) ** 2))
    else:
        error = float(np.mean((pred[mask] - target[mask]) ** 2))
    return float("inf") if error <= 0 else float(10.0 * np.log10(1.0 / error))


def directional_ssim(pred: np.ndarray, target: np.ndarray, axis: int) -> float:
    """Mean 2D SSIM over slices that contain brain signal."""

    scores = []
    planes = pred.shape[axis]
    for index in range(planes):
        p = np.take(pred, index, axis=axis)
        g = np.take(target, index, axis=axis)
        if np.count_nonzero(g) < 100:
            continue
        scores.append(
            structural_similarity(p, g, data_range=1.0, win_size=7)
        )
    return float(np.mean(scores)) if scores else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description="Literature-style PSNR/SSIM for SR variants.")
    parser.add_argument("--variants", nargs="+", default=["lr", "addcs", "edsr", "minet", "dcamsr", "mccdic", "sanet", "a2cdic"])
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--out-csv", default=str(PROJECT_ROOT / "runs" / "standard_metrics.csv"))
    args = parser.parse_args()

    rows = []
    cases = load_split(args.split)
    if args.max_cases:
        cases = cases[: args.max_cases]
    for case in cases:
        gt = load(EXPORTS / "gt" / f"{case}_t2_gt.nii.gz")
        # Standard skull-stripped evaluation: both volumes are zeroed outside the
        # brain support, so the (meaningless) background cannot dominate PSNR/SSIM.
        brain = gt > 0
        low, high = np.percentile(gt[brain], [0.5, 99.5])
        span = max(float(high - low), 1e-6)
        target = np.where(brain, (gt - low) / span, 0.0)
        for variant in args.variants:
            pred = np.where(brain, (load(variant_path(case, variant)) - low) / span, 0.0)
            rows.append(
                {
                    "case_id": case,
                    "variant": variant,
                    "psnr_whole": psnr(pred, target),
                    "psnr_brain": psnr(pred, target, brain),
                    "ssim_axial": directional_ssim(pred, target, 0),
                    "ssim_coronal": directional_ssim(pred, target, 1),
                    "ssim_sagittal": directional_ssim(pred, target, 2),
                }
            )
        print(f"[standard] {case} done ({len(rows)} rows)", flush=True)

    table = pd.DataFrame(rows)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    metrics = ["psnr_whole", "psnr_brain", "ssim_axial", "ssim_coronal", "ssim_sagittal"]
    summary = table.groupby("variant")[metrics].agg(["mean", "std"]).round(3)
    print(summary.to_string())
    print(f"[standard] written -> {out}")


if __name__ == "__main__":
    main()
