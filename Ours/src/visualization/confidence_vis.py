"""Confidence map visualization helpers."""

from __future__ import annotations

from src.visualization.save_nifti import save_nifti
from src.visualization.save_png import save_three_view_png


def save_confidence_artifacts(confidence_map, nifti_path, three_view_png_path, contrast_png_path=None) -> None:
    """Persist confidence maps as raw NIfTI plus fixed-range and contrast PNGs."""

    save_nifti(confidence_map, nifti_path)
    save_three_view_png(confidence_map, three_view_png_path, cmap="viridis", title="confidence", vmin=0.0, vmax=1.0)
    if contrast_png_path is not None:
        save_three_view_png(confidence_map, contrast_png_path, cmap="viridis", title="confidence contrast")
