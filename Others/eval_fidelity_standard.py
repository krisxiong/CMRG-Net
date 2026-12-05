"""Fidelity / hallucination metrics with a GT-derived mask (no self-estimated mask).

The CMRG ``eval_fidelity.py`` computed its "foreground" metrics from a mask estimated
on the *prediction* itself, which penalises any SR whose brain support differs from
the GT.  Here every metric uses the GT brain mask (GT>0), which is the standard
skull-stripped evaluation region.

Usage:
    python eval_fidelity_standard.py --variants lr addcs minet dcamsr mccdic a2cdic sanet
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
WORK1_ROOT = PROJECT_ROOT.parent / "Ours"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(WORK1_ROOT))

from _shared.dataset import load_split  # noqa: E402
from src.evaluation.image_metrics import compute_image_metrics  # noqa: E402

EXPORTS = WORK1_ROOT / "outputs" / "inference" / "brats1251_exports"


def _load_helper():
    spec = importlib.util.spec_from_file_location("work1_eval_fidelity", WORK1_ROOT / "scripts" / "eval_fidelity.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load(path: Path) -> np.ndarray:
    return np.transpose(nib.load(str(path)).get_fdata(dtype=np.float32), (2, 1, 0))


def variant_path(case: str, variant: str) -> Path:
    if variant == "lr":
        return EXPORTS / "baseline" / f"{case}_t2_lr.nii.gz"
    return EXPORTS / variant / f"{case}_t2_sr.nii.gz"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fidelity metrics on the GT brain mask.")
    parser.add_argument("--variants", nargs="+", default=["lr", "addcs", "minet", "dcamsr", "mccdic", "a2cdic", "sanet"])
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--max-cases", type=int, default=0)
    parser.add_argument("--out-csv", default=str(PROJECT_ROOT / "runs" / "fidelity_standard.csv"))
    args = parser.parse_args()

    helper = _load_helper()
    cases = load_split(args.split)
    if args.max_cases:
        cases = cases[: args.max_cases]

    rows = []
    for case in cases:
        gt = load(EXPORTS / "gt" / f"{case}_t2_gt.nii.gz")
        brain = gt > 0
        for variant in args.variants:
            pred = load(variant_path(case, variant))
            metrics = compute_image_metrics(pred, gt, valid_mask=brain)
            edge_fp, edge_fn = helper.edge_false_positive_rate(pred, gt, brain)
            rows.append(
                {
                    "case_id": case,
                    "variant": variant,
                    "psnr_brain": metrics["foreground_psnr"],
                    "ssim_brain": metrics["foreground_ssim"],
                    "hfen_brain": metrics["foreground_hfen"],
                    "gcc_brain": metrics["foreground_gcc"],
                    "throughplane_ssim": metrics["throughplane_ssim"],
                    "edge_fp_rate": edge_fp,
                    "edge_fn_rate": edge_fn,
                    "blob_excess": helper.bright_blob_excess(pred, gt, brain),
                    "hist_js": helper.histogram_js(pred, gt, brain),
                    "contrast_ratio": helper.contrast_ratio(pred, gt, brain),
                }
            )
        print(f"[fid] {case} done ({len(rows)} rows)", flush=True)

    table = pd.DataFrame(rows)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    summary = table.drop(columns=["case_id"]).groupby("variant").agg(["mean", "std"]).round(4)
    print(summary.to_string())
    print(f"[fid] written -> {out}")


if __name__ == "__main__":
    main()
