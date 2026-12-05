"""Protocol-compatible MONAI baselines for Work1 reconstruction."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import SegResNet


class InterpolationBaseline(nn.Module):
    """Return the interpolated degraded target unchanged for formal comparison."""

    def __init__(self, _config: dict[str, Any]):
        super().__init__()
        # Keeps the output connected to an optimizer-compatible parameter while
        # preserving the exact interpolation baseline prediction.
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        target_lr_interp: torch.Tensor,
        reference_hr: torch.Tensor | None,
        reference_edge: torch.Tensor | None,
        metadata_vector: torch.Tensor,
        aux_reference_hr: dict[str, torch.Tensor] | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        del reference_hr, reference_edge, metadata_vector, aux_reference_hr
        # The interpolation comparator must remain exactly non-learned even if
        # passed through the shared trainer for one validation epoch.
        residual = self.anchor * torch.zeros_like(target_lr_interp)
        if valid_mask is not None:
            residual = residual * _resized_valid_mask(valid_mask, target_lr_interp)
        recon_hr = target_lr_interp + residual
        confidence = torch.ones_like(recon_hr)
        if valid_mask is not None:
            confidence = confidence * _resized_valid_mask(valid_mask, target_lr_interp)
        return _baseline_outputs(recon_hr, residual, confidence)


class MonaiResidualSegResNet(nn.Module):
    """Residual 3D SegResNet baseline with target-only or direct-concat input."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        model_cfg = config["model"]
        self.fusion_type = str(model_cfg.get("fusion_type", "target_only")).lower()
        if self.fusion_type not in {"target_only", "concat"}:
            raise ValueError(
                "monai_seg_resnet supports model.fusion_type 'target_only' or 'concat', "
                f"got {self.fusion_type!r}."
            )
        in_channels = 1 if self.fusion_type == "target_only" else 3
        init_filters = int(model_cfg.get("baseline_init_filters", model_cfg.get("base_channels", 8)))
        if init_filters < 8 or init_filters % 8 != 0:
            raise ValueError("model.baseline_init_filters must be a multiple of 8 and at least 8 for MONAI SegResNet.")
        self.backbone = SegResNet(
            spatial_dims=3,
            init_filters=init_filters,
            in_channels=in_channels,
            out_channels=1,
            dropout_prob=float(model_cfg.get("dropout", 0.0)) or None,
            blocks_down=tuple(int(value) for value in model_cfg.get("baseline_blocks_down", [1, 1, 2, 2])),
            blocks_up=tuple(int(value) for value in model_cfg.get("baseline_blocks_up", [1, 1, 1])),
        )

    def forward(
        self,
        target_lr_interp: torch.Tensor,
        reference_hr: torch.Tensor | None,
        reference_edge: torch.Tensor | None,
        metadata_vector: torch.Tensor,
        aux_reference_hr: dict[str, torch.Tensor] | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        del metadata_vector, aux_reference_hr
        if self.fusion_type == "target_only":
            model_input = target_lr_interp
        else:
            if reference_hr is None or reference_edge is None:
                raise ValueError("concat baseline requires reference_hr and reference_edge.")
            model_input = torch.cat([target_lr_interp, reference_hr, reference_edge], dim=1)
        residual = self.backbone(model_input)
        if valid_mask is not None:
            residual = residual * _resized_valid_mask(valid_mask, target_lr_interp)
        recon_hr = target_lr_interp + residual
        # Baseline models do not claim uncertainty calibration. The neutral map
        # retains the shared output contract without adding a confidence head.
        confidence = torch.ones_like(recon_hr)
        if valid_mask is not None:
            confidence = confidence * _resized_valid_mask(valid_mask, target_lr_interp)
        return _baseline_outputs(recon_hr, residual, confidence)


def _resized_valid_mask(valid_mask: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mask = (valid_mask > 0).to(dtype=target.dtype, device=target.device)
    if tuple(mask.shape[-3:]) != tuple(target.shape[-3:]):
        mask = F.interpolate(mask, size=target.shape[-3:], mode="nearest")
    return mask


def _baseline_outputs(
    recon_hr: torch.Tensor,
    residual: torch.Tensor,
    confidence: torch.Tensor,
) -> dict[str, Any]:
    return {
        "recon_hr": recon_hr,
        "recon_hr_masked": recon_hr,
        "residual": residual,
        "confidence": confidence,
        "confidence_map": confidence,
        "gate_maps": {},
        "features": {},
    }
