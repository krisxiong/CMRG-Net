"""Build paper-style comparison figures that expose through-plane differences."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.utils.io import ensure_dir
from src.visualization.save_png import compute_shared_display_range


VIEW_ORDER = (
    ("coronal", lambda array: array[:, array.shape[1] // 2, :]),
    ("sagittal", lambda array: array[:, :, array.shape[2] // 2]),
    ("axial", lambda array: array[array.shape[0] // 2]),
)


def _to_numpy(volume) -> np.ndarray:
    if hasattr(volume, "detach"):
        volume = volume.detach().cpu().numpy()
    array = np.asarray(volume)
    if array.ndim == 5:
        array = array[0, 0]
    elif array.ndim == 4:
        array = array[0]
    return array.astype(np.float32)


def save_case_comparison_panel(volumes: dict[str, object], path: str | Path, cmap: str = "gray") -> None:
    """Save a multi-view comparison panel for aligned DHW volumes."""

    path = Path(path)
    ensure_dir(path.parent)
    values = [_to_numpy(volume) for volume in volumes.values()]
    vmin, vmax = compute_shared_display_range(values, percentile=1.0)

    fig, axes = plt.subplots(len(VIEW_ORDER), len(volumes), figsize=(4 * len(volumes), 3.5 * len(VIEW_ORDER)))
    if len(VIEW_ORDER) == 1 and len(volumes) == 1:
        axes = np.asarray([[axes]])
    elif len(VIEW_ORDER) == 1:
        axes = np.asarray([axes])
    elif len(volumes) == 1:
        axes = np.asarray([[axis] for axis in axes])

    items = list(volumes.items())
    for row_index, (view_name, extractor) in enumerate(VIEW_ORDER):
        for col_index, (name, volume) in enumerate(items):
            axis = axes[row_index, col_index]
            array = _to_numpy(volume)
            axis.imshow(extractor(array), cmap=cmap, vmin=vmin, vmax=vmax)
            if row_index == 0:
                axis.set_title(name)
            if col_index == 0:
                axis.set_ylabel(view_name, rotation=90, fontsize=11)
            axis.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _lesion_bbox(seg: np.ndarray, margin: int = 6) -> tuple[slice, slice, slice] | None:
    mask = seg > 0
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    starts = np.maximum(coords.min(axis=0) - margin, 0)
    stops = np.minimum(coords.max(axis=0) + margin + 1, mask.shape)
    return tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))


def save_lesion_zoom_panel(volumes: dict[str, object], seg_mask: object, path: str | Path, cmap: str = "gray") -> None:
    """Save a lesion-centered comparison panel for aligned DHW volumes."""

    path = Path(path)
    ensure_dir(path.parent)
    seg = _to_numpy(seg_mask)
    bbox = _lesion_bbox(seg)
    if bbox is None:
        save_case_comparison_panel(volumes, path, cmap=cmap)
        return
    cropped = {name: _to_numpy(volume)[bbox] for name, volume in volumes.items()}
    cropped_seg = seg[bbox] > 0
    values = list(cropped.values())
    vmin, vmax = compute_shared_display_range(values, percentile=1.0)

    fig, axes = plt.subplots(1, len(cropped), figsize=(4 * len(cropped), 4))
    if len(cropped) == 1:
        axes = np.asarray([axes])
    items = list(cropped.items())
    for axis, (name, volume) in zip(axes, items):
        slice_index = volume.shape[0] // 2
        axis.imshow(volume[slice_index], cmap=cmap, vmin=vmin, vmax=vmax)
        if cropped_seg.any():
            axis.contour(cropped_seg[slice_index].astype(float), levels=[0.5], colors="lime", linewidths=0.8)
        axis.set_title(name)
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
