"""LPIPS (Zhang et al., CVPR 2018) on skull-stripped axial slices.

LPIPS is a 2D perceptual metric; we run it slice-by-slice on the axial plane and
average over slices that contain brain, which is the standard way to report it for
3D medical volumes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from _shared.dataset import load_split  # noqa: E402

EXPORTS = PROJECT_ROOT.parent / "Ours" / "outputs" / "inference" / "brats1251_exports"


def load(path: Path) -> np.ndarray:
    return np.transpose(nib.load(str(path)).get_fdata(dtype=np.float32), (2, 1, 0))


def variant_path(case: str, variant: str) -> Path:
    name = "baseline" if variant == "lr" else variant
    suffix = "_t2_lr.nii.gz" if variant == "lr" else "_t2_sr.nii.gz"
    return EXPORTS / name / f"{case}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description="LPIPS per case.")
    parser.add_argument("--variants", nargs="+", default=["lr", "addcs", "edsr", "minet", "dcamsr", "mccdic", "sanet", "a2cdic"])
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--net", default="alex", choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--out-csv", default=str(PROJECT_ROOT / "runs" / "lpips_test127.csv"))
    args = parser.parse_args()

    import lpips

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metric = lpips.LPIPS(net=args.net, verbose=False).to(device).eval()

    cases = load_split(args.split)
    if args.max_cases:
        cases = cases[: args.max_cases]

    rows = []
    for case in cases:
        gt = load(EXPORTS / "gt" / f"{case}_t2_gt.nii.gz")
        mask = gt > 0
        low, high = np.percentile(gt[mask], [0.5, 99.5])
        span = max(float(high - low), 1e-6)
        target = np.where(mask, (gt - low) / span, 0.0)
        target_t = torch.from_numpy(target).float().to(device)
        for variant in args.variants:
            pred = np.where(mask, (load(variant_path(case, variant)) - low) / span, 0.0)
            pred_t = torch.from_numpy(pred).float().to(device)
            scores = []
            for index in range(target.shape[0]):
                if np.count_nonzero(target[index]) < 100:
                    continue
                a = (pred_t[index].unsqueeze(0).unsqueeze(0) * 2 - 1).repeat(1, 3, 1, 1)
                b = (target_t[index].unsqueeze(0).unsqueeze(0) * 2 - 1).repeat(1, 3, 1, 1)
                with torch.no_grad():
                    scores.append(float(metric(a, b).item()))
            rows.append({"case_id": case, "variant": variant, "lpips": float(np.mean(scores))})
        print(f"[lpips] {case} done", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(args.out_csv, index=False)
    print(table.groupby("variant")["lpips"].agg(["mean", "std"]).round(4).to_string())
    print(f"[lpips] written -> {args.out_csv}")


if __name__ == "__main__":
    main()
