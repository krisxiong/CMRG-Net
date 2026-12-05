"""Gate-map visualization helpers."""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import torch
import torch.nn.functional as F

from src.visualization.save_nifti import save_nifti
from src.visualization.save_png import save_three_view_png


def reduce_gate_map(gate_dict: dict) -> np.ndarray:
    """Collapse channel and spatial gates into a single visualization volume."""

    spatial = gate_dict["spatial_gate"].detach().cpu().numpy()[0, 0]
    channel = gate_dict["channel_gate"].detach().cpu().numpy()[0, :, 0, 0, 0].mean()
    return (spatial * float(channel)).astype(np.float32)


def resolve_gate_output_dir(case_dir: Path, mode: str) -> Path:
    """Return a clean, mode-aware directory for gate artifacts.

    Formal, publication-facing outputs live under ``gate/``. Debug-only gate
    artifacts are pushed into ``debug/gate/...`` so implementation details do
    not pollute the main case directory.
    """

    if mode == "full_volume":
        return case_dir / "gate"
    if mode == "fixed_patch":
        return case_dir / "debug" / "gate" / "fixed_patch"
    if mode == "sliding_window_debug":
        return case_dir / "debug" / "gate" / "sliding_window"
    if mode == "none":
        return case_dir / "debug" / "gate" / "disabled"
    raise ValueError(f"Unsupported gate output mode: {mode}")


def gate_artifact_paths(output_dir: Path, scale_name: str) -> dict[str, Path]:
    """Build concise, stable artifact paths for one gate scale."""

    stem = str(scale_name)
    return {
        "nifti": output_dir / f"{stem}.nii.gz",
        "three_view": output_dir / f"{stem}.png",
        "contrast_three_view": output_dir / f"{stem}_contrast.png",
        "masked_three_view": output_dir / f"{stem}_masked.png",
        "stats": output_dir / f"{stem}_stats.json",
    }


def _foreground_to_gate_shape(foreground_mask, shape: tuple[int, int, int]) -> np.ndarray:
    """Resize a foreground mask to the saved gate-map shape."""

    if foreground_mask is None:
        return np.ones(shape, dtype=np.float32)
    if isinstance(foreground_mask, torch.Tensor):
        mask = foreground_mask.detach().float().cpu()
    else:
        mask = torch.as_tensor(foreground_mask, dtype=torch.float32)
    mask = mask.squeeze()
    if mask.ndim != 3:
        raise ValueError(f"Expected a 3D foreground mask after squeezing, got shape {tuple(mask.shape)}")
    mask = mask.reshape(1, 1, *mask.shape)
    if tuple(mask.shape[-3:]) != tuple(shape):
        mask = F.interpolate(mask, size=shape, mode="nearest")
    return (mask[0, 0].numpy() > 0).astype(np.float32)


def _array_stats(array: np.ndarray) -> dict[str, float | list[int]]:
    """Summarize a finite array for collapse diagnostics."""

    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {"shape": list(array.shape), "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "p01": 0.0, "p99": 0.0, "nonzero_ratio": 0.0}
    return {
        "shape": list(array.shape),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "p01": float(np.percentile(finite, 1.0)),
        "p99": float(np.percentile(finite, 99.0)),
        "nonzero_ratio": float(np.mean(np.abs(finite) > 1e-6)),
    }


def _gate_stats(gate_dict: dict, reduced_volume: np.ndarray) -> dict[str, object]:
    """Summarize spatial, channel, and effective gate values."""

    spatial = gate_dict["spatial_gate"].detach().cpu().numpy()[0, 0].astype(np.float32)
    channel = gate_dict["channel_gate"].detach().cpu().numpy()[0, :, 0, 0, 0].astype(np.float32)
    return {
        "effective_gate": _array_stats(reduced_volume),
        "spatial_gate": _array_stats(spatial),
        "channel_gate": _array_stats(channel),
    }


def save_gate_artifacts(
    gate_dict: dict,
    nifti_path,
    three_view_png_path=None,
    foreground_mask=None,
    masked_png_path=None,
    contrast_png_path=None,
    stats_path=None,
) -> None:
    """Save one canonical gate volume plus one canonical three-view figure.

    Masked PNGs are optional debug views and are disabled by default in the
    experiment config. The raw/effective gate remains the primary artifact.
    """

    volume = reduce_gate_map(gate_dict)
    display_volume = np.nan_to_num(volume, nan=0.0, posinf=1.0, neginf=0.0)
    save_nifti(volume, nifti_path)
    if stats_path is None:
        stats_path = Path(str(nifti_path).removesuffix(".nii.gz") + "_stats.json")
    stats_path = Path(stats_path)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(_gate_stats(gate_dict, display_volume), indent=2), encoding="utf-8")
    if three_view_png_path is not None:
        save_three_view_png(display_volume, three_view_png_path, cmap="magma", title="gate", vmin=0.0, vmax=1.0)
    if contrast_png_path is None and three_view_png_path is not None:
        contrast_png_path = Path(three_view_png_path).with_name(Path(three_view_png_path).stem + "_contrast.png")
    if contrast_png_path is not None:
        save_three_view_png(display_volume, contrast_png_path, cmap="magma", title="gate contrast")

    if masked_png_path is None:
        return
    foreground = _foreground_to_gate_shape(foreground_mask, volume.shape)
    masked_volume = volume * foreground
    masked_display = np.nan_to_num(masked_volume, nan=0.0, posinf=1.0, neginf=0.0)
    save_three_view_png(masked_display, masked_png_path, cmap="magma", title="masked gate", vmin=0.0, vmax=1.0)
