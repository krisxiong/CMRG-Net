"""Image-quality metrics for volumetric reconstruction."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_laplace
from skimage.metrics import normalized_root_mse, peak_signal_noise_ratio, structural_similarity


def _to_numpy(volume: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(volume, torch.Tensor):
        volume = volume.detach().cpu().numpy()
    volume = np.asarray(volume)
    if volume.ndim == 4:
        volume = volume[0]
    return volume.astype(np.float32)


def _finite_values(*arrays: np.ndarray) -> np.ndarray:
    values = [array[np.isfinite(array)] for array in arrays if array.size > 0]
    if not values:
        return np.asarray([], dtype=np.float32)
    return np.concatenate(values, axis=0)


def _data_range(target: np.ndarray) -> float:
    """One GT-only range shared by all methods and regions for this case."""
    values = target[np.isfinite(target)]
    if values.size == 0:
        raise ValueError('Cannot evaluate a target without finite voxels.')
    return float(max(values.max() - values.min(), 1e-6))


def _safe_corrcoef(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float32).reshape(-1)
    second = np.asarray(second, dtype=np.float32).reshape(-1)
    if first.size == 0 or second.size == 0:
        return 0.0
    if np.std(first) < 1e-6 or np.std(second) < 1e-6:
        return 1.0 if np.allclose(first, second, atol=1e-6) else 0.0
    return float(np.corrcoef(first, second)[0, 1])


def compute_gcc(pred: np.ndarray | torch.Tensor, target: np.ndarray | torch.Tensor) -> float:
    """Gradient cross-correlation used by the validation selector."""

    pred_np = _to_numpy(pred)
    target_np = _to_numpy(target)
    pred_grad = np.stack(np.gradient(pred_np), axis=0).reshape(3, -1)
    target_grad = np.stack(np.gradient(target_np), axis=0).reshape(3, -1)
    correlations = [_safe_corrcoef(pred_axis, target_axis) for pred_axis, target_axis in zip(pred_grad, target_grad)]
    return float(np.mean(correlations))


def compute_masked_gcc(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """Gradient cross-correlation restricted to a valid anatomy mask."""

    if not mask.any():
        return 0.0
    grad_mask = mask.astype(bool)
    pred_grad = np.stack(np.gradient(pred), axis=0)
    target_grad = np.stack(np.gradient(target), axis=0)
    correlations = [
        _safe_corrcoef(pred_axis[grad_mask], target_axis[grad_mask])
        for pred_axis, target_axis in zip(pred_grad, target_grad)
    ]
    return float(np.mean(correlations))


def _safe_ssim(pred: np.ndarray, target: np.ndarray, data_range: float) -> float:
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    if pred.shape != target.shape:
        raise ValueError(f'SSIM expects matching shapes, got {pred.shape} and {target.shape}.')
    if pred.size == 0:
        return 0.0
    if np.allclose(pred, target, atol=1e-6) and np.std(pred) < 1e-6 and np.std(target) < 1e-6:
        return 1.0
    min_dim = min(pred.shape)
    if min_dim < 3:
        mse = float(np.mean((pred - target) ** 2))
        denom = float(np.var(target) + 1e-6)
        return float(max(0.0, 1.0 - mse / denom))
    win_size = 7 if min_dim >= 7 else max(3, min_dim // 2 * 2 - 1)
    if win_size < 3:
        mse = float(np.mean((pred - target) ** 2))
        denom = float(np.var(target) + 1e-6)
        return float(max(0.0, 1.0 - mse / denom))
    return float(structural_similarity(pred, target, data_range=data_range, win_size=win_size))


def _slicewise_ssim(pred: np.ndarray, target: np.ndarray, axis: int, data_range: float) -> float:
    pred_slices = np.moveaxis(pred, axis, 0)
    target_slices = np.moveaxis(target, axis, 0)
    scores: list[float] = []
    for pred_slice, target_slice in zip(pred_slices, target_slices):
        if np.max(np.abs(pred_slice)) < 1e-6 and np.max(np.abs(target_slice)) < 1e-6:
            continue
        scores.append(_safe_ssim(pred_slice, target_slice, data_range))
    if not scores:
        return 1.0
    return float(np.mean(scores))


def _mask_to_bbox(mask: np.ndarray, margin: int = 2) -> tuple[slice, slice, slice] | None:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    starts = np.maximum(coords.min(axis=0) - margin, 0)
    stops = np.minimum(coords.max(axis=0) + margin + 1, mask.shape)
    return tuple(slice(int(start), int(stop)) for start, stop in zip(starts, stops))


def _masked_crop(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, margin: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    bbox = _mask_to_bbox(mask, margin=margin)
    if bbox is None:
        return None
    pred_crop = pred[bbox].copy()
    target_crop = target[bbox].copy()
    mask_crop = mask[bbox]
    pred_crop[~mask_crop] = 0.0
    target_crop[~mask_crop] = 0.0
    return pred_crop, target_crop, mask_crop


def _masked_psnr(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, data_range: float) -> float:
    if not mask.any():
        return 0.0
    pred_roi = pred[mask]
    target_roi = target[mask]
    return float(peak_signal_noise_ratio(target_roi, pred_roi, data_range=data_range))


def _masked_mae(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    return float(np.mean(np.abs(pred[mask] - target[mask])))


def _masked_nrmse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return 0.0
    pred_roi = pred[mask]
    target_roi = target[mask]
    denominator = float(np.linalg.norm(target_roi) + 1e-6)
    return float(np.linalg.norm(pred_roi - target_roi) / denominator)


def _masked_ssim(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, data_range: float, margin: int = 2) -> float:
    cropped = _masked_crop(pred, target, mask, margin=margin)
    if cropped is None:
        return 0.0
    pred_crop, target_crop, _ = cropped
    return _safe_ssim(pred_crop, target_crop, data_range)


def _build_shell_mask(mask: np.ndarray, outer_iters: int = 2, inner_iters: int = 1) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    dilated = binary_dilation(mask, iterations=outer_iters)
    eroded = binary_erosion(mask, iterations=inner_iters)
    shell = np.logical_and(dilated, np.logical_not(eroded))
    return shell.astype(bool)


def _z_gradient(volume: np.ndarray) -> np.ndarray:
    return np.diff(volume, axis=0)


def compute_z_gradient_mae(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> float:
    pred_grad = _z_gradient(pred)
    target_grad = _z_gradient(target)
    if mask is not None:
        grad_mask = np.logical_or(mask[:-1], mask[1:])
        if not grad_mask.any():
            return 0.0
        return float(np.mean(np.abs(pred_grad[grad_mask] - target_grad[grad_mask])))
    return float(np.mean(np.abs(pred_grad - target_grad)))


def compute_z_gradient_corr(pred: np.ndarray, target: np.ndarray, mask: np.ndarray | None = None) -> float:
    pred_grad = _z_gradient(pred)
    target_grad = _z_gradient(target)
    if mask is not None:
        grad_mask = np.logical_or(mask[:-1], mask[1:])
        if not grad_mask.any():
            return 0.0
        return _safe_corrcoef(pred_grad[grad_mask], target_grad[grad_mask])
    return _safe_corrcoef(pred_grad, target_grad)


def compute_hfen(pred: np.ndarray, target: np.ndarray, sigma: float = 1.5, mask: np.ndarray | None = None) -> float:
    pred_log = gaussian_laplace(pred, sigma=sigma)
    target_log = gaussian_laplace(target, sigma=sigma)
    if mask is not None:
        if not mask.any():
            return 0.0
        pred_log = pred_log[mask]
        target_log = target_log[mask]
    numerator = float(np.linalg.norm(pred_log - target_log))
    denominator = float(np.linalg.norm(target_log) + 1e-6)
    return numerator / denominator


def _build_lpips_model(enabled: bool, net: str = 'alex') -> Any:
    if not enabled:
        return None
    try:
        import lpips

        return lpips.LPIPS(net=net)
    except Exception as exc:  # pragma: no cover - optional dependency
        warnings.warn(f'LPIPS is unavailable and will be skipped: {exc}')
        return None


def compute_lpips(pred: np.ndarray, target: np.ndarray, lpips_model: Any | None) -> float | None:
    """Approximate 3D LPIPS via three orthogonal center slices."""

    if lpips_model is None:
        return None
    d, h, w = pred.shape
    slices = [
        pred[d // 2],
        pred[:, h // 2, :],
        pred[:, :, w // 2],
    ]
    target_slices = [
        target[d // 2],
        target[:, h // 2, :],
        target[:, :, w // 2],
    ]
    values = []
    for pred_slice, target_slice in zip(slices, target_slices):
        pred_tensor = torch.from_numpy(pred_slice).float().unsqueeze(0).repeat(3, 1, 1).unsqueeze(0)
        target_tensor = torch.from_numpy(target_slice).float().unsqueeze(0).repeat(3, 1, 1).unsqueeze(0)
        pred_tensor = pred_tensor.clamp(-1, 1)
        target_tensor = target_tensor.clamp(-1, 1)
        values.append(float(lpips_model(pred_tensor, target_tensor).mean().item()))
    return float(np.mean(values))


def compute_image_metrics(
    pred: np.ndarray | torch.Tensor,
    target: np.ndarray | torch.Tensor,
    seg_mask: np.ndarray | torch.Tensor | None = None,
    valid_mask: np.ndarray | torch.Tensor | None = None,
    lpips_model: Any | None = None,
    foreground_threshold: float = 1e-6,
) -> dict[str, float]:
    """Compute reconstruction metrics, including through-plane and lesion-focused variants."""

    pred_np = _to_numpy(pred)
    target_np = _to_numpy(target)
    if valid_mask is not None:
        foreground_mask = _to_numpy(valid_mask) > 0
    else:
        foreground_mask = np.abs(target_np) > foreground_threshold
    background_mask = np.logical_not(foreground_mask)
    data_range = _data_range(target_np)
    coronal_ssim = _slicewise_ssim(pred_np, target_np, axis=1, data_range=data_range)
    sagittal_ssim = _slicewise_ssim(pred_np, target_np, axis=2, data_range=data_range)
    metrics = {
        'data_range': data_range,
        'psnr': float(peak_signal_noise_ratio(target_np, pred_np, data_range=data_range)),
        'ssim': _safe_ssim(pred_np, target_np, data_range),
        'axial_ssim': _slicewise_ssim(pred_np, target_np, axis=0, data_range=data_range),
        'coronal_ssim': coronal_ssim,
        'sagittal_ssim': sagittal_ssim,
        'throughplane_ssim': float(0.5 * (coronal_ssim + sagittal_ssim)),
        'nrmse': float(normalized_root_mse(target_np, pred_np)),
        'gcc': compute_gcc(pred_np, target_np),
        'z_grad_mae': compute_z_gradient_mae(pred_np, target_np),
        'z_grad_corr': compute_z_gradient_corr(pred_np, target_np),
        'hfen': compute_hfen(pred_np, target_np),
        'mae': float(np.mean(np.abs(pred_np - target_np))),
        'foreground_ratio': float(np.mean(foreground_mask.astype(np.float32))),
        'foreground_psnr': float('nan'),
        'foreground_ssim': float('nan'),
        'foreground_nrmse': float('nan'),
        'foreground_gcc': float('nan'),
        'foreground_mae': float('nan'),
        'foreground_hfen': float('nan'),
        'foreground_z_grad_mae': float('nan'),
        'foreground_z_grad_corr': float('nan'),
        'background_mae': float('nan'),
        'background_max_abs': float('nan'),
        'lpips': float('nan'),
        'lesion_mae': float('nan'),
        'lesion_psnr': float('nan'),
        'lesion_ssim': float('nan'),
        'lesion_hfen': float('nan'),
        'lesion_z_grad_mae': float('nan'),
        'lesion_z_grad_corr': float('nan'),
        'lesion_shell_mae': float('nan'),
        'lesion_shell_psnr': float('nan'),
        'lesion_shell_ssim': float('nan'),
        'lesion_shell_hfen': float('nan'),
        'lesion_shell_z_grad_mae': float('nan'),
        'lesion_shell_z_grad_corr': float('nan'),
    }
    lpips_value = compute_lpips(pred_np, target_np, lpips_model=lpips_model)
    if lpips_value is not None:
        metrics['lpips'] = lpips_value
    if foreground_mask.any():
        metrics['foreground_psnr'] = _masked_psnr(pred_np, target_np, foreground_mask, data_range)
        metrics['foreground_ssim'] = _masked_ssim(pred_np, target_np, foreground_mask, data_range)
        metrics['foreground_nrmse'] = _masked_nrmse(pred_np, target_np, foreground_mask)
        metrics['foreground_gcc'] = compute_masked_gcc(pred_np, target_np, foreground_mask)
        metrics['foreground_mae'] = _masked_mae(pred_np, target_np, foreground_mask)
        metrics['foreground_hfen'] = compute_hfen(pred_np, target_np, mask=foreground_mask)
        metrics['foreground_z_grad_mae'] = compute_z_gradient_mae(pred_np, target_np, mask=foreground_mask)
        metrics['foreground_z_grad_corr'] = compute_z_gradient_corr(pred_np, target_np, mask=foreground_mask)
    if background_mask.any():
        metrics['background_mae'] = _masked_mae(pred_np, target_np, background_mask)
        metrics['background_max_abs'] = float(np.max(np.abs(pred_np[background_mask] - target_np[background_mask])))
    if seg_mask is not None:
        mask_np = _to_numpy(seg_mask) > 0
        shell_mask = _build_shell_mask(mask_np)
        if mask_np.any():
            metrics['lesion_mae'] = _masked_mae(pred_np, target_np, mask_np)
            metrics['lesion_psnr'] = _masked_psnr(pred_np, target_np, mask_np, data_range)
            metrics['lesion_ssim'] = _masked_ssim(pred_np, target_np, mask_np, data_range)
            metrics['lesion_hfen'] = compute_hfen(pred_np, target_np, mask=mask_np)
            metrics['lesion_z_grad_mae'] = compute_z_gradient_mae(pred_np, target_np, mask=mask_np)
            metrics['lesion_z_grad_corr'] = compute_z_gradient_corr(pred_np, target_np, mask=mask_np)
        if shell_mask.any():
            metrics['lesion_shell_mae'] = _masked_mae(pred_np, target_np, shell_mask)
            metrics['lesion_shell_psnr'] = _masked_psnr(pred_np, target_np, shell_mask, data_range)
            metrics['lesion_shell_ssim'] = _masked_ssim(pred_np, target_np, shell_mask, data_range)
            metrics['lesion_shell_hfen'] = compute_hfen(pred_np, target_np, mask=shell_mask)
            metrics['lesion_shell_z_grad_mae'] = compute_z_gradient_mae(pred_np, target_np, mask=shell_mask)
            metrics['lesion_shell_z_grad_corr'] = compute_z_gradient_corr(pred_np, target_np, mask=shell_mask)
    return metrics


def build_lpips_model_from_config(config: dict[str, Any]) -> Any | None:
    """Instantiate LPIPS if requested in config."""

    lpips_cfg = config.get('evaluation', {}).get('lpips', {})
    return _build_lpips_model(enabled=bool(lpips_cfg.get('enabled', True)), net=str(lpips_cfg.get('net', 'alex')))
