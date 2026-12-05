"""Frozen CMRG protocol reused by the external SR baselines.

This module deliberately *reuses* the already validated CMRG implementation of

* the anisotropic thick-slice degradation operator, and
* the ``physical_intensity_protocol_v3`` intensity mapping,

instead of re-implementing them.  Nothing under ``Ours`` is modified: the
degradation file is loaded read-only by path.

Protocol summary (identical to ``Ours/src/data/dataset_base.py``):

1. non-negative magnitude domain for both target and reference,
2. reference z-score inside its own support mask,
3. target scaled by the 99th percentile of its positive voxels (simulation
   scale, fitting only),
4. thick-slice degradation of the *full volume*,
5. re-normalise both ``HR`` and ``LR-interp`` with the statistics of the LR
   observation inside the reference support mask.
"""

from __future__ import annotations

import contextlib
import hashlib
import random
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WORK1_ROOT = PROJECT_ROOT / "Ours"
DATA_ROOT = WORK1_ROOT / "data" / "raw" / "2023GLI_Train"
SPLIT_CSV = WORK1_ROOT / "experiments" / "splits" / "BRATS_GLI_1251_1001_125_125_patientgrouped.csv"
METADATA_CSV = WORK1_ROOT / "data" / "metadata" / "brats_adult_full_metadata.csv"

# Clinical thick-slice profile of the frozen Work1 main protocol.
CLINICAL_PROFILE: dict[str, Any] = {
    "enabled": True,
    "active_levels": ["mild", "moderate", "severe"],
    "epoch_thresholds": [0, 15, 30],
    "probabilities": {"mild": 0.3, "moderate": 0.5, "severe": 0.2},
    "levels": {
        "mild": {
            "slice_thickness_mm": [2.5, 3.0],
            "slice_spacing_mm": [3.0, 3.5],
            "rician_sigma": [0.005, 0.01],
            "inplane_enabled": False,
            "inplane_blur_sigma": [0.0, 0.0],
            "inplane_scale": [1.0, 1.0],
        },
        "moderate": {
            "slice_thickness_mm": [4.0, 4.0],
            "slice_spacing_mm": [4.0, 5.0],
            "rician_sigma": [0.01, 0.02],
            "inplane_enabled": True,
            "inplane_blur_sigma": [0.4, 0.7],
            "inplane_scale": [1.0, 1.2],
        },
        "severe": {
            "slice_thickness_mm": [5.0, 6.0],
            "slice_spacing_mm": [5.0, 6.5],
            "rician_sigma": [0.02, 0.04],
            "inplane_enabled": True,
            "inplane_blur_sigma": [0.8, 1.2],
            "inplane_scale": [1.2, 1.5],
        },
    },
}

CURRICULUM: dict[str, Any] = {
    "levels": ["mild", "moderate", "severe"],
    "epoch_thresholds": [0, 15, 30],
    "probabilities": {"mild": 0.3, "moderate": 0.5, "severe": 0.2},
}

EVAL_LEVEL = "moderate"


@lru_cache(maxsize=1)
def _degradation_module() -> Any:
    """Import the frozen Work1 degradation module by its real module name.

    It is imported (not re-implemented and not copied) so that the operator is
    byte-identical to the one used by the Work1 main pipeline.  A plain module
    import also keeps the object picklable for DataLoader worker processes.
    """

    directory = str(WORK1_ROOT / "src" / "data")
    if directory not in sys.path:
        sys.path.insert(0, directory)
    import degradation  # noqa: WPS433 - frozen Work1 module, imported read-only

    if not hasattr(degradation, "AnisotropicDegradation3D"):
        raise RuntimeError(f"Unexpected Work1 degradation module: {degradation.__file__}")
    return degradation


def build_degrader() -> Any:
    """Return the Work1 anisotropic thick-slice degradation operator."""

    module = _degradation_module()
    return module.AnisotropicDegradation3D(
        interpolation_mode="trilinear",
        reconstruction_mode="nearest_hold",
        noise_std=0.0,
        gap_probability=0.0,
        psf_model="sinc_hamming",
        default_slice_thickness_mm=4.0,
        default_slice_spacing_mm=4.0,
        default_hr_spacing_z_mm=1.0,
        use_metadata_physical_profile=False,
        clinical_profile=CLINICAL_PROFILE,
    )


def build_curriculum() -> Any:
    """Return the Work1 curriculum sampler (mild -> moderate -> severe)."""

    module = _degradation_module()
    return module.CurriculumLevelScheduler(
        levels=list(CURRICULUM["levels"]),
        epoch_thresholds=list(CURRICULUM["epoch_thresholds"]),
        probabilities=dict(CURRICULUM["probabilities"]),
        enabled=True,
    )


def load_nifti_dhw(path: str | Path) -> np.ndarray:
    """Load one BraTS NIfTI volume as a float32 DHW array (no reorientation)."""

    import nibabel as nib

    image = nib.load(str(path))
    array_xyz = image.get_fdata(dtype=np.float32)
    return np.transpose(array_xyz, (2, 1, 0)).astype(np.float32)


def case_paths(case_id: str, data_root: Path | str = DATA_ROOT) -> tuple[Path, Path]:
    """Return ``(t2w_target_path, t1ce_reference_path)`` for one BraTS case."""

    root = Path(data_root) / case_id
    return root / f"{case_id}-t2w.nii.gz", root / f"{case_id}-t1c.nii.gz"


def stable_seed(*parts: Any) -> int:
    """Deterministic 32-bit seed from the given parts."""

    text = "|".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


@contextlib.contextmanager
def seeded(seed: int):
    """Temporarily fix ``random``/``numpy``/``torch`` RNG states."""

    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed & 0x7FFFFFFF)
        torch.random.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)


def prepare_case(
    case_id: str,
    degrader: Any,
    level: str,
    data_root: Path | str = DATA_ROOT,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the frozen Work1 v3 protocol on one full case volume.

    ``seed`` makes the degradation deterministic for a given case and level, so
    that every baseline (and every epoch) is scored against the exact same LR
    observation, as required by the shared-observation rule.

    Returns ``(target_hr, reference_hr, lr_interp, support_mask)`` all in DHW
    layout, with ``target_hr``/``lr_interp`` re-normalised by the LR statistics
    inside the reference support mask.
    """

    target_path, reference_path = case_paths(case_id, data_root)
    raw_target = np.maximum(load_nifti_dhw(target_path), 0.0)
    raw_reference = np.maximum(load_nifti_dhw(reference_path), 0.0)

    positive = raw_target[raw_target > 0]
    if positive.size == 0:
        raise ValueError(f"Empty raw target for case {case_id}")
    simulation_scale = float(np.percentile(positive, 99))
    if simulation_scale <= 1e-6:
        raise ValueError(f"Invalid simulation scale for case {case_id}")

    support_mask = raw_reference > 0
    if int(np.count_nonzero(support_mask)) < 1000:
        raise ValueError(f"Empty reference support for case {case_id}")
    reference_values = raw_reference[support_mask]
    reference_normalized = np.where(
        support_mask,
        (raw_reference - float(reference_values.mean())) / max(float(reference_values.std()), 1e-6),
        0.0,
    ).astype(np.float32)

    target_hr = torch.from_numpy((raw_target / simulation_scale).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    degrade = lambda: degrader(target_hr, degradation_level=level, metadata_override={"has_gap": 0.0})
    if seed is None:
        _, lr_interp, _ = degrade()
    else:
        with seeded(seed):
            _, lr_interp, _ = degrade()

    mask_tensor = torch.from_numpy(support_mask).unsqueeze(0).unsqueeze(0)
    lr_region = lr_interp[mask_tensor]
    lr_mean = lr_region.mean()
    lr_std = lr_region.std(unbiased=False)
    if not torch.isfinite(lr_std) or float(lr_std) <= 1e-6:
        raise ValueError(f"Degenerate LR statistics for case {case_id}")

    target_hr = (target_hr - lr_mean) / lr_std
    lr_interp = (lr_interp - lr_mean) / lr_std

    return (
        target_hr.squeeze(0).squeeze(0).numpy().astype(np.float32),
        reference_normalized,
        lr_interp.squeeze(0).squeeze(0).numpy().astype(np.float32),
        support_mask,
    )
