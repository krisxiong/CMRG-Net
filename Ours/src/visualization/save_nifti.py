"""Utilities for writing reconstructed volumes to NIfTI."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from src.utils.io import ensure_dir


def _to_numpy(volume) -> np.ndarray:
    if hasattr(volume, "detach"):
        volume = volume.detach().cpu().numpy()
    array = np.asarray(volume)
    if array.ndim == 5:
        array = array[0, 0]
    elif array.ndim == 4:
        array = array[0]
    return array.astype(np.float32)


def save_nifti(volume, path: str | Path, spacing_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> None:
    """Save a DHW volume as a NIfTI file."""

    path = Path(path)
    ensure_dir(path.parent)
    array_dhw = _to_numpy(volume)
    array_xyz = np.transpose(array_dhw, (2, 1, 0))
    affine = np.diag([spacing_xyz[0], spacing_xyz[1], spacing_xyz[2], 1.0]).astype(np.float32)
    nib.save(nib.Nifti1Image(array_xyz, affine), str(path))
