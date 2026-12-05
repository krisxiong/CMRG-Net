"""Run frozen CMRG checkpoints over a held-out split and export T2 volumes for downstream tasks.

Outputs, per case:
  <out>/<group>/<case>_t2_sr.nii.gz     reconstruction from a trained group (addcs/concat/...)
  <out>/gt/<case>_t2_gt.nii.gz          ground-truth HR T2 (same grid/preprocessing as the SR input)
  <out>/baseline/<case>_t2_lr.nii.gz    degraded input T2 after interpolation (no SR)

All volumes keep the raw T2 affine so downstream MONAI pipelines can mix them with the
native T1/T1CE/FLAIR/seg channels.

Usage:
    python scripts/run_sr_inference.py --run-root outputs/runs/cmrg_addcs_50ep \
        --groups addcs concat addc --split test --out-root outputs/inference/brats1251_exports
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.brats_dataset import BraTSDataset  # noqa: E402
from src.data.collate import CaseBatchCollator  # noqa: E402
from src.evaluation.inference import forward_reconstruction_model, run_sliding_window_reconstruction  # noqa: E402
from src.models.cmrg import build_model  # noqa: E402
from src.utils.checkpoint import load_checkpoint  # noqa: E402
from src.utils.config import apply_overrides, load_config  # noqa: E402
from src.utils.io import ensure_dir  # noqa: E402
from src.utils.mixed_precision import autocast_context  # noqa: E402

CONFIG_PATH = PROJECT_ROOT / "configs" / "phase2_mask_preservation_v3.yaml"
GROUP_OVERRIDES = {
    "addcs": ["model.fusion_type=addcs", "model.use_reference=True"],
    "addc": ["model.fusion_type=addc", "model.use_reference=True"],
    "concat": ["model.fusion_type=concat", "model.use_reference=True"],
    "target_only": ["model.fusion_type=target_only", "model.use_reference=False"],
}
DATASET_PRESETS = {
    "full": (
        "data/metadata/brats_adult_full_metadata.csv",
        "experiments/splits/BRATS_GLI_1251_1001_125_125_patientgrouped.csv",
    ),
    "men": (
        "data/metadata/brats_men_metadata.csv",
        "experiments/splits/BraTS_MEN_750_125_125_patientgrouped.csv",
    ),
}


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    return value


def save_volume(volume: torch.Tensor, path: Path, affine: np.ndarray) -> None:
    array_dhw = volume.detach().float().cpu().numpy()
    while array_dhw.ndim > 3:
        array_dhw = array_dhw[0]
    array_xyz = np.transpose(array_dhw, (2, 1, 0))
    ensure_dir(path.parent)
    nib.save(nib.Nifti1Image(array_xyz.astype(np.float32), affine), str(path))


def raw_t2_affine(metadata_csv: Path, case_id: str) -> np.ndarray:
    import pandas as pd

    df = pd.read_csv(metadata_csv)
    row = df[(df["case_id"] == case_id) & (df["modality"] == "T2")].iloc[0]
    return nib.load(str(PROJECT_ROOT / str(row["filepath"]))).affine


def build_config(group: str, dataset: str) -> dict:
    metadata_rel, split_rel = DATASET_PRESETS[dataset]
    config = apply_overrides(load_config(CONFIG_PATH), GROUP_OVERRIDES[group])
    config["data"]["metadata_csv"] = str(PROJECT_ROOT / metadata_rel)
    config["data"]["split_file"] = str(PROJECT_ROOT / split_rel)
    config["output"]["overwrite"] = True
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SR T2 volumes for downstream segmentation.")
    parser.add_argument("--run-root", required=True, help="Training run root holding <group>/*/checkpoints.")
    parser.add_argument("--groups", nargs="+", default=["addcs", "concat", "addc"])
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--dataset", default="full", choices=sorted(DATASET_PRESETS))
    parser.add_argument("--checkpoint", default="best_fullval_ssim.ckpt")
    parser.add_argument("--out-root", default="outputs/inference/brats1251_exports")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--save-baselines", action="store_true", default=True)
    args = parser.parse_args()

    out_root = ensure_dir(PROJECT_ROOT / args.out_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata_csv = PROJECT_ROOT / DATASET_PRESETS[args.dataset][0]

    # Dataset and geometry are shared across groups (same split, same degradation seed).
    base_config = build_config(args.groups[0], args.dataset)
    dataset = BraTSDataset(base_config, split=args.split, training=False)
    collator = CaseBatchCollator()

    affines = {record["case_id"]: None for record in dataset.records}
    done = set()

    for group in args.groups:
        ckpt_candidates = sorted((PROJECT_ROOT / args.run_root / group).glob(f"**/{args.checkpoint}"))
        if not ckpt_candidates:
            raise FileNotFoundError(f"No {args.checkpoint} found under {args.run_root / group}")
        ckpt_path = ckpt_candidates[-1]
        config = build_config(group, args.dataset)
        model = build_model(config).to(device)
        payload = load_checkpoint(str(ckpt_path), map_location=device)
        state = payload["model"] if "model" in payload else payload
        model.load_state_dict(state)
        model.eval()
        amp_enabled = bool(config["runtime"].get("amp", True)) and device.type == "cuda"
        amp_dtype = str(config["runtime"].get("amp_dtype", "float16"))
        print(f"[sr] group={group} ckpt={ckpt_path} cases={len(dataset.records)}", flush=True)

        for index in range(len(dataset.records)):
            if args.max_cases is not None and index >= args.max_cases:
                break
            case_id = str(dataset.records[index]["case_id"])
            if affines.get(case_id) is None:
                affines[case_id] = raw_t2_affine(metadata_csv, case_id)
            start = time.perf_counter()
            batch = collator([dataset[index]])
            batch = to_device(batch, device)
            with torch.no_grad(), autocast_context(device.type, enabled=amp_enabled, dtype=amp_dtype):
                outputs = run_sliding_window_reconstruction(
                    batch=batch,
                    config=config,
                    forward_fn=lambda window_batch: forward_reconstruction_model(model, window_batch),
                )
            elapsed = time.perf_counter() - start
            sr_volume = outputs["recon_hr"]
            save_volume(sr_volume, out_root / group / f"{case_id}_t2_sr.nii.gz", affines[case_id])
            if args.save_baselines and case_id not in done:
                save_volume(batch["target_hr"][0], out_root / "gt" / f"{case_id}_t2_gt.nii.gz", affines[case_id])
                save_volume(batch["target_lr_interp"][0], out_root / "baseline" / f"{case_id}_t2_lr.nii.gz", affines[case_id])
                if batch.get("seg_mask") is not None:
                    seg = batch["seg_mask"][0].detach().cpu().numpy()
                    if seg.ndim == 4:
                        seg = seg[0]
                    ensure_dir(out_root / "seg")
                    nib.save(
                        nib.Nifti1Image(np.transpose(seg, (2, 1, 0)).astype(np.uint8), affines[case_id]),
                        str(out_root / "seg" / f"{case_id}_seg.nii.gz"),
                    )
                done.add(case_id)
            print(f"[sr] {group} {index + 1}/{len(dataset.records)} {case_id} {elapsed:.1f}s", flush=True)

    print(f"[sr] done -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
