"""Image metrics used for model selection during the 20-epoch reproduction."""

from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity


def psnr(prediction: np.ndarray, target: np.ndarray, data_range: float | None = None) -> float:
    """Peak SNR with the dynamic range taken from the reference patch."""

    error = float(np.mean((prediction.astype(np.float64) - target.astype(np.float64)) ** 2))
    if error <= 0:
        return float("inf")
    if data_range is None:
        data_range = float(target.max() - target.min())
    data_range = max(float(data_range), 1e-6)
    return float(10.0 * np.log10(data_range ** 2 / error))


def ssim(prediction: np.ndarray, target: np.ndarray, data_range: float | None = None) -> float:
    """Structural similarity with the dynamic range taken from the reference patch."""

    if data_range is None:
        data_range = float(target.max() - target.min())
    data_range = max(float(data_range), 1e-6)
    return float(
        structural_similarity(
            prediction.astype(np.float64),
            target.astype(np.float64),
            data_range=data_range,
        )
    )
