"""Radiomics feature reproducibility of SR variants against the GT reference (T2 only).

Protocol
--------
* ROI is always the GT tumour mask, so every variant is measured on identical voxels:
  WT = labels {1,2,3}, TC = {1,3}, ET = {3}.
* All volumes of a case are mapped with **one shared affine** taken from the GT
  foreground statistics (mean/std of ``gt > 0``).  The export pipeline z-scores each
  volume independently, which would otherwise inject a per-variant intensity rescaling
  into every first-order/texture feature; the shared mapping removes that artefact
  while leaving genuine intensity differences intact.
* Features: pyradiomics Original image type, IBSI-compatible settings
  (fixed bin width 0.25, no resampling; volumes are already 1 mm isotropic).
  Shape features are excluded by construction: the mask is the GT mask for every
  variant, so shape/volume descriptors are identical (ICC = 1) and carry no information.
* Reproducibility: ICC(2,1) two-way random effects, absolute agreement, single
  measurement, plus Lin's CCC, GT vs variant over the test cases.

Usage
-----
    python eval_radiomics.py extract --variants gt lr concat addc addcs ...
    python eval_radiomics.py analyze
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

OURS_ROOT = Path(__file__).resolve().parents[2] / "Ours"
EXPORTS = OURS_ROOT / "outputs" / "inference" / "brats1251_exports"
SPLIT_CSV = OURS_ROOT / "experiments" / "splits" / "BRATS_GLI_1251_1001_125_125_patientgrouped.csv"
RUNS = OURS_ROOT / "outputs" / "downstream" / "radiomics"
PARTS = RUNS / "_parts"

DEFAULT_VARIANTS = [
    "gt", "lr",
    "edsr", "minet", "dcamsr", "mccdic", "sanet", "a2cdic",
    "concat", "addc", "addcs",
]

ROIS = {
    "WT": ("wt", lambda seg: seg > 0),
    "TC": ("tc", lambda seg: (seg == 1) | (seg == 3)),
    "ET": ("et", lambda seg: seg == 3),
}

FEATURE_CLASSES = ["firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]

SETTINGS = dict(
    binWidth=0.25,
    normalize=False,
    resampledPixelSpacing=None,
    interpolator=None,
    label=1,
    geometryTolerance=1e-4,
    correctMask=True,
    minimumROIDimensions=2,
    minimumROISize=10,
)


# --------------------------------------------------------------------------- io
def load_split(split: str) -> list[str]:
    with open(SPLIT_CSV, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return sorted(row["case_id"] for row in rows if row["split"] == split)


def variant_path(case: str, variant: str) -> Path:
    if variant == "gt":
        return EXPORTS / "gt" / f"{case}_t2_gt.nii.gz"
    if variant == "lr":
        return EXPORTS / "baseline" / f"{case}_t2_lr.nii.gz"
    return EXPORTS / variant / f"{case}_t2_sr.nii.gz"


def load_array(path: Path) -> np.ndarray:
    import nibabel as nib

    return np.asanyarray(nib.load(str(path)).dataobj).astype(np.float32)


# ------------------------------------------------------------------- extraction
def _extractor():
    from radiomics import featureextractor

    extractor = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
    extractor.disableAllFeatures()
    extractor.enableFeaturesByName(**{name: [] for name in FEATURE_CLASSES})
    return extractor


def _to_sitk(array: np.ndarray, affine: np.ndarray):
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(np.asarray(array, dtype=np.float32))
    image.SetSpacing(tuple(float(v) for v in np.sqrt((affine[:3, :3] ** 2).sum(axis=0))))
    image.SetOrigin(tuple(float(v) for v in affine[:3, 3]))
    return image


def extract_case(case: str, variants: list[str], force: bool = False, parts: Path | None = None) -> Path:
    import logging

    import nibabel as nib

    logging.getLogger("radiomics").setLevel(logging.ERROR)
    logging.getLogger("radiomics").disabled = True

    parts = parts or PARTS
    out_path = parts / f"{case}.csv"
    if out_path.exists() and not force:
        return out_path

    gt_path = EXPORTS / "gt" / f"{case}_t2_gt.nii.gz"
    seg_path = EXPORTS / "seg" / f"{case}_seg.nii.gz"
    if not gt_path.exists() or not seg_path.exists():
        return out_path

    gt = load_array(gt_path)
    seg = np.asanyarray(nib.load(str(seg_path)).dataobj).astype(np.int16)
    if seg.shape != gt.shape:
        return out_path
    affine = np.asarray(nib.load(str(gt_path)).affine, dtype=np.float64)

    brain = gt > 0
    if not np.any(brain):
        return out_path
    mean_gt = float(gt[brain].mean())
    std_gt = float(gt[brain].std()) or 1.0

    masks = {}
    for roi, (_, selector) in ROIS.items():
        mask = selector(seg)
        if int(mask.sum()) < int(SETTINGS["minimumROISize"]):
            continue
        masks[roi] = mask

    rows = []
    extractor = _extractor()
    for variant in variants:
        path = variant_path(case, variant)
        if not path.exists():
            continue
        volume = (load_array(path) - mean_gt) / std_gt
        image = _to_sitk(volume, affine)
        for roi, mask in masks.items():
            label = _to_sitk(mask.astype(np.uint8), affine)
            try:
                result = extractor.execute(image, label)
            except Exception:  # noqa: BLE001 - degenerate ROI / geometry edge case
                continue
            for key, value in result.items():
                if not key.startswith("original_"):
                    continue
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if not np.isfinite(numeric):
                    continue
                feature_class, feature_name = key[len("original_"):].split("_", 1)
                rows.append((case, variant, roi, feature_class, feature_name, numeric))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "variant", "roi", "feature_class", "feature", "value"])
        writer.writerows(rows)
    return out_path


# ----------------------------------------------------------------------- stats
def icc21(mat: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement."""

    values = np.asarray(mat, dtype=np.float64)
    n, k = values.shape
    if n < 3 or k < 2:
        return float("nan")
    grand = values.mean()
    row_means = values.mean(axis=1)
    col_means = values.mean(axis=0)
    ss_total = float(((values - grand) ** 2).sum())
    ss_rows = float(k * ((row_means - grand) ** 2).sum())
    ss_cols = float(n * ((col_means - grand) ** 2).sum())
    ss_err = ss_total - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n
    if denom <= 0:
        return float("nan")
    return float((ms_rows - ms_err) / denom)


def lin_ccc(x: np.ndarray, y: np.ndarray) -> float:
    mx, my = float(x.mean()), float(y.mean())
    sx, sy = float(x.std(ddof=1)), float(y.std(ddof=1))
    if sx <= 0 or sy <= 0:
        return float("nan")
    dx = x - mx
    dy = y - my
    denom_r = float(np.sqrt(float((dx * dx).sum()) * float((dy * dy).sum())))
    if denom_r <= 0:
        return float("nan")
    r = float((dx * dy).sum()) / denom_r
    denom = sx**2 + sy**2 + (mx - my) ** 2
    return float(2 * r * sx * sy / denom) if denom > 0 else float("nan")


def bootstrap_median_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(finite, size=(n_boot, finite.size), replace=True)
    medians = np.median(draws, axis=1)
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def analyze(feature_csv: Path, out_dir: Path) -> None:
    import pandas as pd

    table = pd.read_csv(feature_csv, encoding="utf-8")
    table["feature_key"] = table["feature_class"] + ":" + table["feature"]
    variants = [v for v in table["variant"].unique() if v != "gt"]
    rows = []
    for roi in table["roi"].unique():
        subset = table[table["roi"] == roi]
        pivot = subset.pivot_table(index="case_id", columns=["variant", "feature_key"], values="value")
        features = sorted({feat for (_, feat) in pivot.columns})
        for variant in variants:
            per_feature = []
            for feature in features:
                try:
                    gt_values = pivot[("gt", feature)]
                    var_values = pivot[(variant, feature)]
                except KeyError:
                    continue
                frame = pd.concat([gt_values, var_values], axis=1).dropna()
                if len(frame) < 10:
                    continue
                x = frame.iloc[:, 0].to_numpy(dtype=np.float64)
                y = frame.iloc[:, 1].to_numpy(dtype=np.float64)
                if np.allclose(x, x[0]) and np.allclose(y, y[0]):
                    continue
                icc = icc21(np.column_stack([x, y]))
                ccc = lin_ccc(x, y)
                feature_class = feature.split(":")[0]
                per_feature.append(
                    {
                        "roi": roi,
                        "variant": variant,
                        "feature_class": feature_class,
                        "feature": feature.split(":", 1)[1],
                        "n_cases": int(len(frame)),
                        "icc": icc,
                        "ccc": ccc,
                        "gt_mean": float(x.mean()),
                        "variant_mean": float(y.mean()),
                        "relative_bias": float((y.mean() - x.mean()) / (abs(x.mean()) + 1e-9)),
                    }
                )
            if not per_feature:
                continue
            icc_values = np.array([item["icc"] for item in per_feature])
            ccc_values = np.array([item["ccc"] for item in per_feature])
            low, high = bootstrap_median_ci(icc_values)
            rows.append(
                {
                    "roi": roi,
                    "variant": variant,
                    "n_features": len(per_feature),
                    "median_icc": float(np.nanmedian(icc_values)),
                    "median_icc_ci_low": low,
                    "median_icc_ci_high": high,
                    "mean_icc": float(np.nanmean(icc_values)),
                    "pct_icc_ge_090": float(np.nanmean(icc_values >= 0.90) * 100),
                    "pct_icc_ge_075": float(np.nanmean(icc_values >= 0.75) * 100),
                    "pct_icc_lt_050": float(np.nanmean(icc_values < 0.50) * 100),
                    "median_ccc": float(np.nanmedian(ccc_values)),
                    "pct_ccc_ge_090": float(np.nanmean(ccc_values >= 0.90) * 100),
                    "median_abs_relative_bias": float(np.nanmedian(np.abs([i["relative_bias"] for i in per_feature]))),
                }
            )
            out_dir.joinpath("_tmp").mkdir(parents=True, exist_ok=True)
            pd.DataFrame(per_feature).to_csv(
                out_dir / "_tmp" / f"per_feature_{roi}_{variant}.csv", index=False, encoding="utf-8"
            )

    summary = pd.DataFrame(rows)
    summary_path = out_dir / "radiomics_summary_test127.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8")

    detail = []
    for path in sorted((out_dir / "_tmp").glob("per_feature_*.csv")):
        detail.append(pd.read_csv(path, encoding="utf-8"))
    detail_path = out_dir / "radiomics_icc_test127.csv"
    pd.concat(detail, ignore_index=True).to_csv(detail_path, index=False, encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"[radiomics] summary -> {summary_path}")
    print(f"[radiomics] per-feature -> {detail_path}")


# ------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(description="Radiomics reproducibility of SR variants (T2, GT masks).")
    parser.add_argument("stage", choices=["extract", "analyze"])
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--parts-dir", default=None, help="Per-case cache directory (default runs/_radiomics_parts).")
    parser.add_argument("--merge-out", default=None, help="Merged CSV path (default runs/radiomics_features_<split>.csv).")
    parser.add_argument("--features", default=None, help="Feature CSV consumed by the analyze stage.")
    args = parser.parse_args()

    if args.stage == "analyze":
        feature_csv = Path(args.features) if args.features else RUNS / f"radiomics_features_{args.split}.csv"
        analyze(feature_csv, RUNS)
        return

    cases = load_split(args.split)
    if args.max_cases:
        cases = cases[: args.max_cases]
    parts = Path(args.parts_dir) if args.parts_dir else PARTS
    parts.mkdir(parents=True, exist_ok=True)
    print(f"[radiomics] cases={len(cases)} variants={len(args.variants)} rois={list(ROIS)}", flush=True)

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_case, case, args.variants, args.force, parts): case for case in cases}
        for future in as_completed(futures):
            future.result()
            done += 1
            if done % 10 == 0 or done == len(cases):
                print(f"[radiomics] {done}/{len(cases)}", flush=True)

    merged = Path(args.merge_out) if args.merge_out else RUNS / f"radiomics_features_{args.split}.csv"
    with open(merged, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "variant", "roi", "feature_class", "feature", "value"])
        for case in cases:
            part = parts / f"{case}.csv"
            if not part.exists():
                continue
            with open(part, encoding="utf-8") as inner:
                reader = csv.reader(inner)
                next(reader, None)
                writer.writerows(reader)
    print(f"[radiomics] merged -> {merged}", flush=True)


if __name__ == "__main__":
    main()
