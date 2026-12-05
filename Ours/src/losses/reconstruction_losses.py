"""Reconstruction losses used across training phases."""

from __future__ import annotations

import torch
import torch.nn as nn
from monai.losses import SSIMLoss


class CharbonnierLoss(nn.Module):
    """Robust L1 loss."""

    def __init__(self, epsilon: float = 1e-3):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        return torch.sqrt(diff * diff + self.epsilon * self.epsilon).mean()


def build_reconstruction_loss(loss_type: str = "charbonnier") -> nn.Module:
    """Create the requested reconstruction loss."""

    if loss_type == "charbonnier":
        return CharbonnierLoss()
    if loss_type == "l1":
        return nn.L1Loss()
    raise ValueError(f"Unsupported reconstruction loss: {loss_type}")


def apply_valid_mask_pair(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same valid anatomy mask to prediction and target."""

    if valid_mask is None:
        return pred, target
    mask = (valid_mask > 0).to(dtype=pred.dtype, device=pred.device)
    if tuple(mask.shape[-3:]) != tuple(pred.shape[-3:]):
        mask = torch.nn.functional.interpolate(mask, size=pred.shape[-3:], mode="nearest")
    return pred * mask, target * mask


def _resolve_ssim_data_range(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Estimate a stable SSIM data range from the current batch."""

    finite_values = torch.cat([pred.detach().reshape(-1), target.detach().reshape(-1)])
    finite_values = finite_values[torch.isfinite(finite_values)]
    if finite_values.numel() == 0:
        return 1.0
    data_min = float(finite_values.min().item())
    data_max = float(finite_values.max().item())
    data_range = max(data_max - data_min, 1e-3)
    return data_range


def ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute 3D SSIM loss with an intensity range matched to the batch."""

    if pred.device.type == "cuda":
        with torch.autocast(device_type="cuda", enabled=False):
            pred_32 = pred.float()
            target_32 = target.float()
            data_range = _resolve_ssim_data_range(pred_32, target_32)
            return SSIMLoss(spatial_dims=3, data_range=data_range)(pred_32, target_32)
    pred_32 = pred.float()
    target_32 = target.float()
    data_range = _resolve_ssim_data_range(pred_32, target_32)
    return SSIMLoss(spatial_dims=3, data_range=data_range)(pred_32, target_32)
