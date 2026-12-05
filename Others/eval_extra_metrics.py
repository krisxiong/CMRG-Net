"""Literature-defined fidelity metrics not yet reported: GMSD, MS-SSIM, RMSE/MAE/NRMSE, edge P/R/F1.

Definitions (all standard, no custom masks beyond the GT skull-strip):
  * GMSD  - Xue et al., "Gradient Magnitude Similarity Deviation", IEEE TIP 2014:
            Prewitt gradients -> 2x2 mean-pooled similarity map -> GMSD = std of map,
            reported here as similarity (1 - GMSD) averaged over axial slices.
  * MS-SSIM - Wang et al., "Multiscale structural similarity", 2003: 5 scales with
            weights (0.0448, 0.2856, 0.3001, 0.2363, 0.1333), 2x2 mean downsampling.
  * Edge P/R/F1 - Sobel magnitude, threshold at the 90th percentile of the GT edge
            magnitude, 1-voxel dilation tolerance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, sobel
from skimage.metrics import structural_similarity

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from _shared.dataset import load_split  # noqa: E402

EXPORTS = PROJECT_ROOT.parent / "Ours" / "outputs" / "inference" / "brats1251_exports"
MS_WEIGHTS = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])


def load(path: Path) -> np.ndarray:
    return np.transpose(nib.load(str(path)).get_fdata(dtype=np.float32), (2, 1, 0))


def variant_path(case: str, variant: str) -> Path:
    name = "baseline" if variant == "lr" else variant
    suffix = "_t2_lr.nii.gz" if variant == "lr" else "_t2_sr.nii.gz"
    return EXPORTS / name / f"{case}{suffix}"


def gmsd_slice(pred: np.ndarray, target: np.ndarray, data_range: float) -> float:
    kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32) / 3.0
    from scipy.ndimage import convolve
    gx_p, gy_p = convolve(pred, kernel), convolve(pred, kernel.T)
    gx_t, gy_t = convolve(target, kernel), convolve(target, kernel.T)
    mag_p = np.sqrt(gx_p ** 2 + gy_p ** 2)
    mag_t = np.sqrt(gx_t ** 2 + gy_t ** 2)
    c = 0.0026 * data_range
    sim = (2 * mag_p * mag_t + c) / (mag_p ** 2 + mag_t ** 2 + c)
    pooled = (sim[:-1, :-1] + sim[1:, :-1] + sim[:-1, 1:] + sim[1:, 1:]) / 4.0
    return float(1.0 - np.std(pooled))


def msssim_slice(pred: np.ndarray, target: np.ndarray, data_range: float) -> float:
    scores = []
    p, t = pred, target
    for _ in range(5):
        if min(p.shape) < 11:
            scores.append(scores[-1] if scores else 0.0)
        else:
            scores.append(structural_similarity(p, t, data_range=data_range, win_size=11))
        height, width = p.shape[0] // 2 * 2, p.shape[1] // 2 * 2
        p, t = p[:height, :width], t[:height, :width]
        p = (p[0::2, 0::2] + p[1::2, 0::2] + p[0::2, 1::2] + p[1::2, 1::2]) / 4.0
        t = (t[0::2, 0::2] + t[1::2, 0::2] + t[0::2, 1::2] + t[1::2, 1::2]) / 4.0
    return float(np.prod(np.power(np.maximum(scores, 1e-6), MS_WEIGHTS)))


def slice_means(pred: np.ndarray, target: np.ndarray, data_range: float) -> tuple[float, float]:
    gmsd_scores, ms_scores = [], []
    for index in range(pred.shape[0]):
        p = pred[index]
        t = target[index]
        if np.count_nonzero(t) == 0:
            continue
        gmsd_scores.append(gmsd_slice(p, t, data_range))
        ms_scores.append(msssim_slice(p, t, data_range))
    return float(np.mean(gmsd_scores)), float(np.mean(ms_scores))


def edge_scores(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    mag_p = np.sqrt(sobel(pred, 0) ** 2 + sobel(pred, 1) ** 2 + sobel(pred, 2) ** 2)
    mag_t = np.sqrt(sobel(target, 0) ** 2 + sobel(target, 1) ** 2 + sobel(target, 2) ** 2)
    threshold = np.percentile(mag_t[mask], 90)
    edge_t = (mag_t > threshold) & mask
    edge_p = (mag_p > threshold) & mask
    if edge_t.sum() == 0 or edge_p.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    hit_p = binary_dilation(edge_t, iterations=1)
    hit_t = binary_dilation(edge_p, iterations=1)
    precision = float((edge_p & hit_p).sum() / edge_p.sum())
    recall = float((edge_t & hit_t).sum() / edge_t.sum())
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def main() -> None:
    parser = argparse.ArgumentParser(description="GMSD / MS-SSIM / RMSE / edge P-R-F1 on skull-stripped SR.")
    parser.add_argument("--variants", nargs="+", default=["lr", "addcs", "edsr", "minet", "dcamsr", "mccdic", "sanet", "a2cdic"])
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--out-csv", default=str(PROJECT_ROOT / "runs" / "extra_metrics_test127.csv"))
    args = parser.parse_args()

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
        for variant in args.variants:
            pred = np.where(mask, (load(variant_path(case, variant)) - low) / span, 0.0)
            diff = pred - target
            rmse = float(np.sqrt(np.mean(diff[mask] ** 2)))
            mae = float(np.mean(np.abs(diff[mask])))
            nrmse = float(np.sqrt(np.mean(diff[mask] ** 2)) / (np.std(target[mask]) + 1e-6))
            gmsd_score, msssim = slice_means(pred, target, 1.0)
            precision, recall, f1 = edge_scores(pred, target, mask)
            rows.append(
                {
                    "case_id": case,
                    "variant": variant,
                    "rmse": rmse, "mae": mae, "nrmse": nrmse,
                    "gmsd_similarity": gmsd_score, "ms_ssim": msssim,
                    "edge_precision": precision, "edge_recall": recall, "edge_f1": f1,
                }
            )
        print(f"[extra] {case} done ({len(rows)} rows)", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(args.out_csv, index=False)
    metrics = ["rmse", "mae", "nrmse", "gmsd_similarity", "ms_ssim", "edge_precision", "edge_recall", "edge_f1"]
    print(table.groupby("variant")[metrics].mean().round(4).to_string())
    print(f"[extra] written -> {args.out_csv}")


if __name__ == "__main__":
    main()
