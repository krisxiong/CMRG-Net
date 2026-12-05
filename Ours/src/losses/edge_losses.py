"""Gradient and edge-alignment losses."""

from __future__ import annotations

import torch


def _gradient_magnitude(volume: torch.Tensor) -> torch.Tensor:
    dz = volume[:, :, 1:, :, :] - volume[:, :, :-1, :, :]
    dy = volume[:, :, :, 1:, :] - volume[:, :, :, :-1, :]
    dx = volume[:, :, :, :, 1:] - volume[:, :, :, :, :-1]
    dz = torch.nn.functional.pad(dz, (0, 0, 0, 0, 0, 1))
    dy = torch.nn.functional.pad(dy, (0, 0, 0, 1, 0, 0))
    dx = torch.nn.functional.pad(dx, (0, 1, 0, 0, 0, 0))
    return torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-6)


def gradient_consistency_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Penalize mismatch between gradient magnitudes."""

    pred_grad = _gradient_magnitude(pred)
    target_grad = _gradient_magnitude(target)
    if mask is not None:
        return (torch.abs(pred_grad - target_grad) * mask).sum() / (mask.sum() + 1e-6)
    return torch.abs(pred_grad - target_grad).mean()
