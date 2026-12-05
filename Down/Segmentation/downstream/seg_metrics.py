"""Segmentation metrics for the downstream BraTS task, with a fidelity / hallucination focus.

Reported per region (WT, TC, ET):
  * overlap      : Dice, Surface Dice at 1 mm, HD95
  * detection    : precision, recall, predicted/GT volume ratio
  * hallucination: false-positive volume, remote false-positive components (invented
                   structure far from the true lesion), remote false-positive volume

Empty-GT cases (e.g. no enhancing tumour) are handled explicitly: Dice / HD95 / Surface
Dice are NaN and excluded from the mean, while the number of such cases is reported so
the ET score cannot be silently inflated by empty volumes.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, generate_binary_structure, label

REGIONS = ("WT", "TC", "ET")
STRUCTURE = generate_binary_structure(3, 1)


def binarize(probabilities: np.ndarray, threshold: float = 0.5, enforce_nesting: bool = True) -> np.ndarray:
    """Sigmoid probabilities -> nested WT / TC / ET masks (ET ⊂ TC ⊂ WT)."""

    masks = np.asarray(probabilities) > threshold
    if enforce_nesting and masks.shape[0] >= 3:
        masks[2] &= masks[1]
        masks[1] &= masks[0]
    return masks


def _surface(mask: np.ndarray) -> np.ndarray:
    return mask & ~binary_erosion(mask, STRUCTURE, border_value=0)


def dice_per_region(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Dice per region; NaN when the ground truth region is empty."""

    scores: dict[str, float] = {}
    for index, name in enumerate(REGIONS):
        pred_bin = pred[index] > 0.5
        target_bin = target[index] > 0.5
        target_sum = int(target_bin.sum())
        if target_sum == 0:
            scores[name] = float("nan")
            continue
        pred_sum = int(pred_bin.sum())
        scores[name] = float(2.0 * np.logical_and(pred_bin, target_bin).sum() / (pred_sum + target_sum))
    return scores


def surface_dice_per_region(
    pred: np.ndarray, target: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0), tolerance: float = 1.0
) -> dict[str, float]:
    """Surface Dice at a fixed tolerance (mm); NaN when either mask is empty."""

    scores: dict[str, float] = {}
    for index, name in enumerate(REGIONS):
        pred_bin = pred[index] > 0.5
        target_bin = target[index] > 0.5
        if pred_bin.sum() == 0 or target_bin.sum() == 0:
            scores[name] = float("nan")
            continue
        pred_surface = _surface(pred_bin)
        target_surface = _surface(target_bin)
        if pred_surface.sum() == 0 or target_surface.sum() == 0:
            scores[name] = float("nan")
            continue
        distance_to_target = distance_transform_edt(~target_surface, sampling=spacing)
        distance_to_pred = distance_transform_edt(~pred_surface, sampling=spacing)
        matched_pred = float((distance_to_target[pred_surface] <= tolerance).sum())
        matched_target = float((distance_to_pred[target_surface] <= tolerance).sum())
        scores[name] = 0.5 * (matched_pred / pred_surface.sum() + matched_target / target_surface.sum())
    return scores


def hd95_per_region(
    pred: np.ndarray, target: np.ndarray, spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> dict[str, float]:
    """95th-percentile Hausdorff distance; NaN for empty GT, worst-case for an empty prediction."""

    diagonal = float(np.linalg.norm(np.asarray(pred.shape[1:], dtype=float) * np.asarray(spacing)))
    distances: dict[str, float] = {}
    for index, name in enumerate(REGIONS):
        pred_bin = pred[index] > 0.5
        target_bin = target[index] > 0.5
        if target_bin.sum() == 0:
            distances[name] = float("nan")
            continue
        if pred_bin.sum() == 0:
            distances[name] = diagonal
            continue
        pred_surface = _surface(pred_bin)
        target_surface = _surface(target_bin)
        if pred_surface.sum() == 0 or target_surface.sum() == 0:
            distances[name] = diagonal
            continue
        distance_to_pred = distance_transform_edt(~pred_surface, sampling=spacing)
        distance_to_target = distance_transform_edt(~target_surface, sampling=spacing)
        surface_distances = np.concatenate([distance_to_target[pred_surface], distance_to_pred[target_surface]])
        distances[name] = float(np.percentile(surface_distances, 95))
    return distances


def hallucination_per_region(
    pred: np.ndarray,
    target: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    remote_margin: int = 2,
    min_component_mm3: float = 50.0,
) -> dict[str, float]:
    """False-positive burden, separating border error from invented remote lesions."""

    voxel_volume = float(np.prod(spacing))
    scores: dict[str, float] = {}
    for index, name in enumerate(REGIONS):
        pred_bin = pred[index] > 0.5
        target_bin = target[index] > 0.5
        true_positive = float(np.logical_and(pred_bin, target_bin).sum())
        false_positive = float(np.logical_and(pred_bin, ~target_bin).sum())
        false_negative = float(np.logical_and(~pred_bin, target_bin).sum())
        target_volume = float(target_bin.sum())

        scores[f"precision_{name.lower()}"] = true_positive / max(true_positive + false_positive, 1.0) if pred_bin.any() else float("nan")
        scores[f"recall_{name.lower()}"] = true_positive / max(true_positive + false_negative, 1.0)
        scores[f"fp_volume_mm3_{name.lower()}"] = false_positive * voxel_volume
        scores[f"fp_ratio_{name.lower()}"] = false_positive / max(target_volume, 1.0)
        scores[f"volume_ratio_{name.lower()}"] = float(pred_bin.sum()) / max(target_volume, 1.0)

        # Invented structure: predicted voxels far from the GT lesion, grouped into blobs.
        remote = pred_bin & ~binary_dilation(target_bin, STRUCTURE, iterations=remote_margin)
        if remote.any():
            components, count = label(remote, structure=STRUCTURE)
            sizes = np.bincount(components.reshape(-1))[1:]
            large = sizes[sizes * voxel_volume >= min_component_mm3]
            scores[f"remote_fp_components_{name.lower()}"] = float(large.size)
            scores[f"remote_fp_volume_mm3_{name.lower()}"] = float(large.sum() * voxel_volume)
        else:
            scores[f"remote_fp_components_{name.lower()}"] = 0.0
            scores[f"remote_fp_volume_mm3_{name.lower()}"] = 0.0
    return scores


def case_metrics(
    probabilities: np.ndarray,
    target: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    threshold: float = 0.5,
) -> dict[str, float]:
    """All segmentation metrics for one case (probabilities or hard masks accepted)."""

    pred = binarize(probabilities, threshold=threshold) if probabilities.dtype.kind == "f" else (probabilities > 0.5)
    target_bin = target > 0.5
    dice = dice_per_region(pred, target_bin)
    surface = surface_dice_per_region(pred, target_bin, spacing)
    hd95 = hd95_per_region(pred, target_bin, spacing)
    metrics: dict[str, float] = {}
    for name in REGIONS:
        metrics[f"dice_{name.lower()}"] = dice[name]
        metrics[f"surface_dice_{name.lower()}"] = surface[name]
        metrics[f"hd95_{name.lower()}"] = hd95[name]
    metrics.update(hallucination_per_region(pred, target_bin, spacing))
    for name in REGIONS:
        valid = not np.isnan(metrics[f"dice_{name.lower()}"])
        metrics[f"empty_gt_{name.lower()}"] = 0.0 if valid else 1.0
    return metrics
