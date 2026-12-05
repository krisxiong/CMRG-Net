"""Reconstruction-fidelity audit of SR volumes: does the output stay faithful and invent nothing?

Runs on the exported volumes (gt / lr / concat / addc / addcs) of a split and measures:
  - healthy anatomy fidelity   (brain minus dilated lesion): PSNR / SSIM / MAE / HFEN
  - lesion & peri-lesion fidelity (inside GT lesion, and a 2-voxel shell)
  - structure agreement        : gradient cross-correlation, through-plane SSIM
  - invented structure         : edge false-positive rate, hyperintense blob volume outside the lesion
  - intensity / noise sanity   : histogram JS divergence in brain, brain mean / contrast shift,
                                 background leak fraction, noise ratio outside the head

CPU only. Usage:
    python scripts/eval_fidelity.py --export-root outputs/inference/brats1251_exports --split test
    python scripts/eval_fidelity.py --variants gt lr addcs --max-cases 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import binary_dilation, binary_erosion, label

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.image_metrics import compute_image_metrics  # noqa: E402
from src.utils.io import ensure_dir  # noqa: E402

DEFAULT_EXPORT_ROOT = "outputs/inference/brats1251_exports"
DEFAULT_SPLIT_CSV = "experiments/splits/BRATS_GLI_1251_1001_125_125_patientgrouped.csv"
VARIANTS = ["gt", "lr", "concat", "addc", "addcs"]
EXPORT_DIRS = {"gt": "gt", "lr": "baseline", "concat": "concat", "addc": "addc", "addcs": "addcs"}
EXPORT_SUFFIX = {"lr": "_t2_lr.nii.gz"}

SUMMARY_METRICS = [
    "healthy_psnr", "healthy_ssim", "healthy_mae", "healthy_hfen",
    "lesion_psnr", "lesion_ssim", "lesion_mae",
    "lesion_shell_mae", "lesion_shell_ssim",
    "foreground_gcc", "throughplane_ssim",
    "edge_fp_rate", "bright_blob_excess", "hist_js", "contrast_ratio",
    "brain_mean_shift", "brain_std_ratio", "bg_leak_frac", "outside_noise_ratio",
]
LOWER_IS_BETTER = {
    "healthy_mae", "healthy_hfen", "lesion_mae", "lesion_shell_mae",
    "edge_fp_rate", "bright_blob_excess", "hist_js", "bg_leak_frac",
    "brain_mean_shift", "outside_noise_ratio",
}
IDEAL = {
    "brain_std_ratio": 1.0, "contrast_ratio": 1.0, "lesion_shell_ssim": 1.0,
    "healthy_ssim": 1.0, "lesion_ssim": 1.0, "foreground_gcc": 1.0, "throughplane_ssim": 1.0,
}


def load_array(path: Path) -> np.ndarray:
    """NIfTI -> DHW float32 array (same convention as the training pipeline)."""

    return np.transpose(nib.load(str(path)).get_fdata(dtype=np.float32), (2, 1, 0))


def variant_path(export_root: Path, case_id: str, variant: str) -> Path:
    suffix = EXPORT_SUFFIX.get(variant, "_t2_gt.nii.gz" if variant == "gt" else "_t2_sr.nii.gz")
    return export_root / EXPORT_DIRS[variant] / f"{case_id}{suffix}"


def edge_false_positive_rate(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Fraction of predicted edges with no GT counterpart within 1 voxel (and the FN counterpart)."""

    pred_grad = np.linalg.norm(np.stack(np.gradient(pred)), axis=0)
    target_grad = np.linalg.norm(np.stack(np.gradient(target)), axis=0)
    threshold = float(np.percentile(target_grad[mask], 90))
    pred_edge = (pred_grad > threshold) & mask
    target_edge = (target_grad > threshold) & mask
    if pred_edge.sum() == 0 or target_edge.sum() == 0:
        return float("nan"), float("nan")
    matched_pred = binary_dilation(target_edge, iterations=1)
    matched_target = binary_dilation(pred_edge, iterations=1)
    fp_rate = float((pred_edge & ~matched_pred).sum() / pred_edge.sum())
    fn_rate = float((target_edge & ~matched_target).sum() / target_edge.sum())
    return fp_rate, fn_rate


def bright_blob_excess(pred: np.ndarray, target: np.ndarray, region: np.ndarray, min_voxels: int = 50) -> float:
    """Excess hyperintense blob volume vs GT (GT's own bright blobs are subtracted)."""

    threshold = float(np.percentile(target[region], 99.5))

    def _volume(image: np.ndarray) -> float:
        blobs = (image > threshold) & region
        if not blobs.any():
            return 0.0
        components, _ = label(blobs)
        sizes = np.bincount(components.reshape(-1))[1:]
        return float(sizes[sizes >= min_voxels].sum())

    return _volume(pred) - _volume(target)


def contrast_ratio(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """Dynamic-range ratio (p99.5-p0.5) of pred over GT; 1.0 means no contrast distortion."""

    pred_range = float(np.percentile(pred[mask], 99.5) - np.percentile(pred[mask], 0.5))
    target_range = float(np.percentile(target[mask], 99.5) - np.percentile(target[mask], 0.5))
    return pred_range / target_range if target_range > 1e-6 else float("nan")


def histogram_js(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, bins: int = 64) -> float:
    """Jensen-Shannon divergence between pred/GT intensity histograms inside the brain."""

    low, high = float(target[mask].min()), float(target[mask].max())
    if high - low < 1e-6:
        return 0.0
    pred_hist, _ = np.histogram(pred[mask], bins=bins, range=(low, high), density=False)
    target_hist, _ = np.histogram(target[mask], bins=bins, range=(low, high), density=False)
    pred_p = pred_hist / max(pred_hist.sum(), 1)
    target_p = target_hist / max(target_hist.sum(), 1)
    mixture = 0.5 * (pred_p + target_p)
    def _kl(first: np.ndarray, second: np.ndarray) -> float:
        positive = first > 0
        return float(np.sum(first[positive] * np.log(first[positive] / second[positive])))
    return float(0.5 * _kl(pred_p, mixture) + 0.5 * _kl(target_p, mixture))


def background_leak_frac(prediction: np.ndarray, background: np.ndarray, reference_level: float) -> float:
    """Fraction of out-of-head voxels carrying signal, i.e. an invented background halo."""

    if background.sum() == 0:
        return float("nan")
    return float((np.abs(prediction[background]) > 0.01 * abs(reference_level)).mean())


def case_metrics(case_id: str, variant: str, export_root: Path) -> dict[str, float]:
    target = load_array(variant_path(export_root, case_id, "gt"))
    seg = load_array(export_root / "seg" / f"{case_id}_seg.nii.gz")
    lesion = seg > 0
    brain = np.abs(target) > 1e-6
    brain = binary_dilation(brain, iterations=2)
    healthy = brain & ~binary_dilation(lesion, iterations=2)
    outside = ~binary_dilation(binary_erosion(brain, iterations=2), iterations=3)
    brain_level = float(np.percentile(target[brain], 99.0))

    if variant == "gt":
        # Self-reference sanity row: perfect scores by construction (PSNR is undefined).
        return {
            "case_id": case_id, "variant": variant,
            "healthy_psnr": float("nan"), "healthy_ssim": 1.0, "healthy_mae": 0.0, "healthy_hfen": 0.0,
            "lesion_psnr": float("nan"), "lesion_ssim": 1.0, "lesion_mae": 0.0,
            "lesion_shell_mae": 0.0, "lesion_shell_ssim": 1.0,
            "foreground_gcc": 1.0, "throughplane_ssim": 1.0,
            "edge_fp_rate": 0.0, "edge_fn_rate": 0.0,
            "bright_blob_excess": 0.0, "hist_js": 0.0, "contrast_ratio": 1.0,
            "brain_mean_shift": 0.0, "brain_std_ratio": 1.0, "bg_leak_frac": 0.0,
            "outside_noise_ratio": 1.0,
        }

    prediction = load_array(variant_path(export_root, case_id, variant))
    whole = compute_image_metrics(prediction, target, seg_mask=lesion, valid_mask=brain)
    healthy_metrics = compute_image_metrics(prediction, target, valid_mask=healthy)
    lesion_metrics = compute_image_metrics(prediction, target, seg_mask=lesion, valid_mask=lesion)

    edge_fp, edge_fn = edge_false_positive_rate(prediction, target, brain)
    noise_ratio = float(
        np.std(prediction[outside]) / (np.std(target[outside]) + 1e-6)
    ) if outside.sum() >= 100 else float("nan")

    row = {
        "case_id": case_id,
        "variant": variant,
        "healthy_psnr": healthy_metrics["foreground_psnr"],
        "healthy_ssim": healthy_metrics["foreground_ssim"],
        "healthy_mae": healthy_metrics["foreground_mae"],
        "healthy_hfen": healthy_metrics["foreground_hfen"],
        "lesion_psnr": lesion_metrics["lesion_psnr"],
        "lesion_ssim": lesion_metrics["lesion_ssim"],
        "lesion_mae": lesion_metrics["lesion_mae"],
        "lesion_shell_mae": lesion_metrics["lesion_shell_mae"],
        "lesion_shell_ssim": lesion_metrics["lesion_shell_ssim"],
        "foreground_gcc": whole["foreground_gcc"],
        "throughplane_ssim": whole["throughplane_ssim"],
        "edge_fp_rate": edge_fp,
        "edge_fn_rate": edge_fn,
        "bright_blob_excess": bright_blob_excess(prediction, target, healthy),
        "hist_js": histogram_js(prediction, target, brain),
        "contrast_ratio": contrast_ratio(prediction, target, brain),
        "brain_mean_shift": float((prediction[brain].mean() - target[brain].mean()) / (target[brain].std() + 1e-6)),
        "brain_std_ratio": float(prediction[brain].std() / (target[brain].std() + 1e-6)),
        "bg_leak_frac": background_leak_frac(prediction, outside, brain_level),
        "outside_noise_ratio": noise_ratio,
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Fidelity / hallucination audit of SR volumes.")
    parser.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    parser.add_argument("--export-root", default=DEFAULT_EXPORT_ROOT)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--split-csv", default=str(PROJECT_ROOT / DEFAULT_SPLIT_CSV))
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--out-csv", default="outputs/downstream/eval/fidelity_audit.csv")
    args = parser.parse_args()

    export_root = PROJECT_ROOT / args.export_root
    split_table = pd.read_csv(args.split_csv)
    cases = sorted(split_table.loc[split_table["split"] == args.split, "case_id"].astype(str).tolist())
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    print(f"[fidelity] export_root={export_root} split={args.split} cases={len(cases)} variants={args.variants}", flush=True)

    rows = []
    for variant in args.variants:
        for position, case_id in enumerate(cases, start=1):
            if not variant_path(export_root, case_id, variant).is_file():
                print(f"[fidelity] skip {variant} {case_id}: export missing", flush=True)
                continue
            row = case_metrics(case_id, variant, export_root)
            rows.append(row)
            print(
                f"[fidelity] {variant} {position}/{len(cases)} {case_id} "
                f"healthy_psnr={row['healthy_psnr']:.2f} lesion_mae={row['lesion_mae']:.4f} "
                f"edge_fp={row['edge_fp_rate']:.3f} blob_excess={row['bright_blob_excess']:.0f} "
                f"bg_leak={row['bg_leak_frac']:.4f}",
                flush=True,
            )

    if not rows:
        raise RuntimeError("No export found; run SR inference for this split first.")

    table = pd.DataFrame(rows)
    out_csv = PROJECT_ROOT / args.out_csv
    ensure_dir(out_csv.parent)
    table.to_csv(out_csv, index=False)

    print(f"\n=== fidelity mean +/- std (n={len(cases)}) ===")
    print(f"{'metric':>24s}" + "".join(f"{variant:>18s}" for variant in args.variants))
    for metric in SUMMARY_METRICS:
        if metric not in table:
            continue
        line = f"{metric:>24s}"
        for variant in args.variants:
            values = table.loc[table["variant"] == variant, metric].astype(float)
            line += f"{values.mean():>10.4f}±{values.std(ddof=1):<6.4f}"
        print(line)

    print("\n=== paired Wilcoxon vs gt (delta = variant - gt) ===")
    print(f"{'metric':>24s}{'variant':>14s}{'delta':>12s}{'p':>10s}{'better':>10s}")
    reference = table[table["variant"] == "gt"].set_index("case_id")
    for variant in args.variants:
        if variant == "gt":
            continue
        current = table[table["variant"] == variant].set_index("case_id")
        for metric in SUMMARY_METRICS:
            if metric not in table:
                continue
            pair = pd.concat([reference[metric], current[metric]], axis=1, keys=["gt", variant]).dropna()
            if len(pair) < 5:
                continue
            diff = pair[variant].astype(float) - pair["gt"].astype(float)
            try:
                p_value = stats.wilcoxon(diff).pvalue
            except ValueError:
                p_value = float("nan")
            better = "gt" if (diff.mean() > 0) == (metric not in LOWER_IS_BETTER) else variant
            print(f"{metric:>24s}{variant:>14s}{diff.mean():>+12.4f}{p_value:>10.4f}{better:>10s}")

    print(f"\n[fidelity] written -> {out_csv}")


if __name__ == "__main__":
    main()
