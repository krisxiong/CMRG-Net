"""PNG visualization helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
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


def compute_shared_display_range(volumes: list[object], percentile: float = 1.0) -> tuple[float, float]:
    """Compute a shared display range for aligned volumes."""

    arrays = []
    for volume in volumes:
        array = _to_numpy(volume)
        finite_values = array[np.isfinite(array)]
        if finite_values.size > 0:
            arrays.append(finite_values.reshape(-1))
    if not arrays:
        return 0.0, 1.0
    values = np.concatenate(arrays, axis=0)
    if values.size == 0:
        return 0.0, 1.0
    low = float(np.percentile(values, percentile))
    high = float(np.percentile(values, 100.0 - percentile))
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low = float(np.min(values))
        high = float(np.max(values))
    if high <= low:
        high = low + 1.0
    return low, high


def save_three_view_png(
    volume,
    path: str | Path,
    cmap: str = "gray",
    title: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Save axial, coronal, and sagittal center slices."""

    path = Path(path)
    ensure_dir(path.parent)
    array = _to_numpy(volume)
    d, h, w = array.shape
    views = [array[d // 2], array[:, h // 2, :], array[:, :, w // 2]]
    display_vmin, display_vmax = (
        compute_shared_display_range([array], percentile=1.0)
        if vmin is None or vmax is None
        else (float(vmin), float(vmax))
    )
    fig, axes = plt.subplots(1, 3, figsize=(9, 3))
    for axis, image, label in zip(axes, views, ["axial", "coronal", "sagittal"]):
        axis.imshow(image, cmap=cmap, vmin=display_vmin, vmax=display_vmax)
        axis.set_title(label)
        axis.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_center_slice_png(
    volume,
    path: str | Path,
    cmap: str = "gray",
    plane: str = "axial",
    title: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    """Save one center slice as a standalone PNG without subplot framing."""

    path = Path(path)
    ensure_dir(path.parent)
    array = _to_numpy(volume)
    d, h, w = array.shape
    if plane == "axial":
        image = array[d // 2]
    elif plane == "coronal":
        image = array[:, h // 2, :]
    elif plane == "sagittal":
        image = array[:, :, w // 2]
    else:
        raise ValueError(f"Unsupported plane: {plane}")
    display_vmin, display_vmax = (
        compute_shared_display_range([array], percentile=1.0)
        if vmin is None or vmax is None
        else (float(vmin), float(vmax))
    )
    fig, axis = plt.subplots(1, 1, figsize=(4, 4))
    axis.imshow(image, cmap=cmap, vmin=display_vmin, vmax=display_vmax)
    axis.axis("off")
    if title:
        axis.set_title(title)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
