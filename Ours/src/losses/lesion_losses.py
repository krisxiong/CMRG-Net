"""Lesion-focused losses for phase-2 and phase-3 training."""

from __future__ import annotations

import torch

from src.losses.edge_losses import gradient_consistency_loss


def lesion_reconstruction_loss(pred: torch.Tensor, target: torch.Tensor, seg_mask: torch.Tensor | None) -> torch.Tensor:
    """Reconstruction loss inside lesion voxels."""

    if seg_mask is None:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)
    lesion_mask = (seg_mask > 0).float()
    return (torch.abs(pred - target) * lesion_mask).sum() / (lesion_mask.sum() + 1e-6)


def lesion_boundary_loss(pred: torch.Tensor, target: torch.Tensor, seg_mask: torch.Tensor | None) -> torch.Tensor:
    """Gradient loss around lesion boundaries."""

    if seg_mask is None:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)
    lesion = (seg_mask > 0).float()
    pooled = torch.nn.functional.max_pool3d(lesion, kernel_size=3, stride=1, padding=1)
    boundary = torch.clamp(pooled - lesion, min=0.0, max=1.0)
    return gradient_consistency_loss(pred, target, mask=boundary)


def global_structure_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Small global structural regularizer."""

    return torch.nn.functional.l1_loss(pred, target)
