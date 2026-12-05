"""MONAI-standard BraTS 2023 GLI segmentation data pipeline (WT / TC / ET).

Cohort facts verified on the raw data (1251 cases):
  * every volume is 240 x 240 x 155, 1.0 mm isotropic, LPS, identical affines;
  * tumour labels take values {0, 1, 2, 3} with 1 = NCR, 2 = ED, 3 = ET.

MONAI ships ``ConvertToMultiChannelBasedOnBratsClassesd`` which assumes the older
BraTS convention (4 = ET). Applied to this cohort it would produce an all-zero ET
channel, so the label mapping is implemented explicitly here:

    WT = label > 0          TC = label in {1, 3}          ET = label == 3

The pipeline follows the MONAI BraTS recipe: Orientationd(RAS), foreground z-score
normalisation per modality, foreground-biased random crops, random flips / 90-degree
rotations, intensity augmentation, and full-volume sliding-window inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from monai.data import CacheDataset, DataLoader, list_data_collate
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    MapTransform,
    Orientationd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandRotate90d,
    RandScaleIntensityd,
    RandShiftIntensityd,
    SpatialPadd,
)
from scipy.ndimage import binary_erosion, generate_binary_structure

OURS_ROOT = Path(__file__).resolve().parents[3] / "Ours"   # .../Ours
METADATA_CSV = OURS_ROOT / "data" / "metadata" / "brats_adult_full_metadata.csv"
# 主划分：BraTS-GLI 1251，患者级 1001 / 125 / 125
SPLIT_811_CSV = OURS_ROOT / "experiments" / "splits" / "BRATS_GLI_1251_1001_125_125_patientgrouped.csv"
SPLIT_5FOLD_CSV = OURS_ROOT / "experiments" / "splits" / "BRATS_GLI_1251_5fold_patientgrouped.csv"

REGIONS = ("WT", "TC", "ET")
MODALITY_TO_COLUMN = {"T1CE": "t1ce", "T2": "t2"}


class ConvertBrats2023Labelsd(MapTransform):
    """Map BraTS 2023 GLI integers (1=NCR, 2=ED, 3=ET) to WT / TC / ET channels."""

    def __init__(self, keys: Iterable[str]) -> None:
        super().__init__(keys)

    def __call__(self, data: dict) -> dict:
        d = dict(data)
        for key in self.keys:
            label = torch.as_tensor(d[key])
            if label.ndim == 4 and label.shape[0] == 1:
                label = label[0]
            label = label[None]
            wt = (label > 0).float()
            tc = ((label == 1) | (label == 3)).float()
            et = (label == 3).float()
            d[key] = torch.cat([wt, tc, et], dim=0)
        return d


class BrainMaskZScored(MapTransform):
    """Z-score each modality over the brain mask taken from the reference T1CE volume.

    BraTS volumes are skull-stripped, so the raw T1CE background is exactly zero. Using that
    mask instead of ``nonzero=True`` avoids a real domain shift: interpolation / SR outputs
    have non-zero background outside the head (measured: 2.3-2.6 % of background voxels with
    values up to ~1300), which would otherwise pull the mean and shrink the variance of the
    intensity distribution the network sees (measured: brain mean +0.19, std 0.88 instead of
    0 / 1). Voxels outside the mask are zeroed so every variant shares identical support.
    """

    def __init__(self, keys: Iterable[str], mask_key: str = "t1ce", erode: int = 1) -> None:
        super().__init__(keys)
        self.mask_key = mask_key
        self.erode = erode

    def __call__(self, data: dict) -> dict:
        d = dict(data)
        reference = d[self.mask_key]
        mask = (reference[0] > 0) if reference.ndim == 4 else (reference > 0)
        if self.erode > 0:
            mask = binary_erosion(mask, generate_binary_structure(3, 1), iterations=self.erode, border_value=0)
        mask_t = torch.as_tensor(mask, dtype=torch.bool)
        if not bool(mask_t.any()):
            raise ValueError("Brain mask from the reference modality is empty.")
        for key in self.keys:
            volume = d[key]
            values = volume[0] if volume.ndim == 4 else volume
            selected = values[mask_t]
            mean = selected.mean()
            std = selected.std(unbiased=False).clamp_min(1e-6)
            normalized = ((values - mean) / std) * mask_t.to(values.dtype)
            d[key] = normalized[None] if volume.ndim == 4 else normalized
        return d


def remap_labels(label: np.ndarray) -> np.ndarray:
    """NumPy version of the label mapping, used by evaluation code."""

    label = np.asarray(label)
    while label.ndim > 3:
        label = label[0]
    return np.stack([
        (label > 0).astype(np.uint8),
        np.isin(label, [1, 3]).astype(np.uint8),
        (label == 3).astype(np.uint8),
    ])


def load_case_index(
    split: str,
    split_csv: str | Path = SPLIT_811_CSV,
    fold: int | None = None,
    fold_csv: str | Path = SPLIT_5FOLD_CSV,
    metadata_csv: str | Path = METADATA_CSV,
) -> pd.DataFrame:
    """Case-level table with native T1CE / T2 / SEG paths for the requested split.

    When ``fold`` is given, ``fold_csv`` defines train/val instead of ``split_csv``:
    the requested fold becomes validation and every other fold becomes training.
    """

    metadata = pd.read_csv(metadata_csv)
    wanted = {"T1CE", "T2"}
    rows = []
    for case_id, group in metadata.groupby("case_id"):
        paths = {
            MODALITY_TO_COLUMN[str(row.modality)]: str(OURS_ROOT / str(row.filepath).replace("\\", "/"))
            for row in group.itertuples()
            if str(row.modality) in wanted
        }
        if set(paths) != {"t1ce", "t2"}:
            continue
        rows.append({
            "case_id": str(case_id),
            "t1ce": paths["t1ce"],
            "t2": paths["t2"],
            "seg": str(OURS_ROOT / str(group["seg_path"].iloc[0]).replace("\\", "/")),
        })
    index = pd.DataFrame(rows)

    if fold is not None:
        table = pd.read_csv(fold_csv)
        if "fold" not in table.columns:
            raise ValueError(f"{fold_csv} has no 'fold' column")
        assigned = table[["case_id", "fold"]].copy()
        if split == "test":
            index = index.iloc[0:0]
        else:
            wanted_folds = [fold] if split == "val" else [f for f in sorted(assigned["fold"].unique()) if f != fold]
            index = index.merge(assigned[assigned["fold"].isin(wanted_folds)], on="case_id", how="inner")
        return index.drop(columns=["fold"], errors="ignore").reset_index(drop=True)

    table = pd.read_csv(split_csv)
    if "split" not in table.columns:
        raise ValueError(f"{split_csv} has no 'split' column")
    index = index.merge(table[["case_id", "split"]], on="case_id", how="inner")
    index = index[index["split"] == split].reset_index(drop=True)
    if index.empty:
        raise ValueError(f"No cases for split='{split}' in {split_csv}")
    return index.drop(columns=["split"])


def apply_variant(index: pd.DataFrame, variant: str, variant_root: str | Path | None) -> pd.DataFrame:
    """Replace the T2 column with the requested LR / SR export when variant != 'gt'."""

    if variant == "gt":
        return index
    if variant_root is None:
        raise ValueError(f"variant='{variant}' requires --variant-root")
    root = Path(variant_root)
    subdir = "baseline" if variant == "lr" else variant
    suffix = "_t2_lr.nii.gz" if variant == "lr" else "_t2_sr.nii.gz"
    paths = [root / subdir / f"{case_id}{suffix}" for case_id in index["case_id"]]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} variant files missing under {root / subdir}, first: {missing[:5]}"
        )
    index = index.copy()
    index["t2"] = [str(path) for path in paths]
    return index


def build_train_transforms(
    patch_size: tuple[int, int, int],
    samples_per_case: int,
) -> Compose:
    """Deterministic pre-processing followed by foreground-biased random crops and augmentation."""

    keys = ["t1ce", "t2", "seg"]
    return Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        BrainMaskZScored(keys=["t1ce", "t2"], mask_key="t1ce", erode=1),
        SpatialPadd(keys=keys, spatial_size=patch_size),
        RandCropByPosNegLabeld(
            keys=keys,
            label_key="seg",
            spatial_size=patch_size,
            pos=2,
            neg=1,
            num_samples=samples_per_case,
            image_key="t1ce",
            image_threshold=0.0,
        ),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
        RandFlipd(keys=keys, prob=0.5, spatial_axis=2),
        RandRotate90d(keys=keys, prob=0.3, max_k=3),
        RandScaleIntensityd(keys=["t1ce", "t2"], factors=0.1, prob=0.3),
        RandShiftIntensityd(keys=["t1ce", "t2"], offsets=0.1, prob=0.3),
        RandGaussianNoised(keys=["t1ce", "t2"], std=0.05, prob=0.2),
        RandGaussianSmoothd(keys=["t1ce", "t2"], sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0), sigma_z=(0.5, 1.0), prob=0.1),
        ConvertBrats2023Labelsd(keys=["seg"]),
        EnsureTyped(keys=keys, track_meta=False),
    ])


def build_eval_transforms() -> Compose:
    """Deterministic full-volume pipeline; windowing happens in the inference helper."""

    keys = ["t1ce", "t2", "seg"]
    return Compose([
        LoadImaged(keys=keys),
        EnsureChannelFirstd(keys=keys),
        Orientationd(keys=keys, axcodes="RAS"),
        BrainMaskZScored(keys=["t1ce", "t2"], mask_key="t1ce", erode=1),
        ConvertBrats2023Labelsd(keys=["seg"]),
        EnsureTyped(keys=keys, track_meta=False),
    ])


def _stack_channels(sample: dict, input_mode: str) -> torch.Tensor:
    return torch.cat([sample["t1ce"], sample["t2"]], dim=0) if input_mode == "t1ce_t2" else sample["t2"]


class BratsSegDataset(torch.utils.data.Dataset):
    """Case-level dataset returning {'image', 'label', 'case_id'}."""

    def __init__(self, index: pd.DataFrame, transform: Compose, input_mode: str) -> None:
        self.index = index.reset_index(drop=True)
        self.transform = transform
        self.input_mode = input_mode

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int):
        row = self.index.iloc[item]
        sample = self.transform({"t1ce": row["t1ce"], "t2": row["t2"], "seg": row["seg"]})
        samples = sample if isinstance(sample, (list, tuple)) else [sample]
        outputs = []
        for single in samples:
            outputs.append({
                "image": _stack_channels(single, self.input_mode).float(),
                "label": single["seg"].float(),
                "case_id": str(row["case_id"]),
            })
        return outputs[0] if len(outputs) == 1 else outputs


def build_train_loader(
    split: str,
    input_mode: str,
    patch_size: tuple[int, int, int],
    batch_size: int,
    samples_per_case: int,
    num_workers: int,
    cache_rate: float,
    seed: int,
    split_csv: str | Path = SPLIT_811_CSV,
    fold: int | None = None,
    variant: str = "gt",
    variant_root: str | Path | None = None,
    max_cases: int | None = None,
) -> tuple[DataLoader, pd.DataFrame]:
    """Training loader; the deterministic part is cached, augmentation is applied per access."""

    index = load_case_index(split, split_csv=split_csv, fold=fold)
    index = apply_variant(index, variant, variant_root)
    if max_cases is not None:
        index = index.head(max_cases)
    transform = build_train_transforms(patch_size, samples_per_case)
    if cache_rate > 0:
        records = [{"t1ce": row.t1ce, "t2": row.t2, "seg": row.seg} for row in index.itertuples()]
        cache_count = max(1, int(round(len(records) * cache_rate)))
        cache = CacheDataset(
            data=records,
            transform=transform,
            cache_num=cache_count,
            num_workers=min(8, max(1, num_workers)),
            progress=True,
            as_contiguous=True,
        )
        dataset = _CachedSegDataset(cache, index, input_mode)
    else:
        dataset = BratsSegDataset(index, transform, input_mode)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=list_data_collate,
        persistent_workers=num_workers > 0,
    ), index


class _CachedSegDataset(torch.utils.data.Dataset):
    """Adapt a CacheDataset of cached volume dicts to the segmentation item format."""

    def __init__(self, cache: CacheDataset, index: pd.DataFrame, input_mode: str) -> None:
        self.cache = cache
        self.index = index.reset_index(drop=True)
        self.input_mode = input_mode

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, item: int):
        sample = self.cache[item]
        case_id = str(self.index.iloc[item]["case_id"])
        samples = sample if isinstance(sample, (list, tuple)) else [sample]
        outputs = [
            {
                "image": _stack_channels(single, self.input_mode).float(),
                "label": single["seg"].float(),
                "case_id": case_id,
            }
            for single in samples
        ]
        return outputs[0] if len(outputs) == 1 else outputs


def build_val_loader(
    split: str,
    input_mode: str,
    num_workers: int = 4,
    split_csv: str | Path = SPLIT_811_CSV,
    fold: int | None = None,
    variant: str = "gt",
    variant_root: str | Path | None = None,
    max_cases: int | None = None,
) -> tuple[DataLoader, pd.DataFrame]:
    """Full-volume validation loader; batch size is fixed to 1 for sliding-window inference."""

    index = load_case_index(split, split_csv=split_csv, fold=fold)
    index = apply_variant(index, variant, variant_root)
    if max_cases is not None:
        index = index.head(max_cases)
    dataset = BratsSegDataset(index, build_eval_transforms(), input_mode)
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=list_data_collate,
        persistent_workers=num_workers > 0,
    ), index
