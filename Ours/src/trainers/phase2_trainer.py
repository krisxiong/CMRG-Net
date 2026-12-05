"""Phase-2 trainer for T1CE-guided T2 structure restoration."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from src.losses.gate_regularization import gate_regularization
from src.losses.lesion_losses import lesion_boundary_loss, lesion_reconstruction_loss
from src.losses.reconstruction_losses import apply_valid_mask_pair, build_reconstruction_loss, ssim_loss
from src.trainers.base_trainer import BaseTrainer


def _masked_local_mean(value: torch.Tensor, mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Compute a masked local mean without letting background dominate."""

    pad = kernel_size // 2
    weighted = F.avg_pool3d(value * mask, kernel_size=kernel_size, stride=1, padding=pad)
    weight = F.avg_pool3d(mask, kernel_size=kernel_size, stride=1, padding=pad).clamp_min(1e-6)
    return weighted / weight


def _local_error_reliability_target(
    local_error: torch.Tensor,
    mask: torch.Tensor,
    lower_quantile: float,
    upper_quantile: float,
    eps: float,
) -> torch.Tensor:
    """Map local reconstruction error to a per-case reliability target.

    Low local error maps toward 1 and high local error maps toward 0 using
    robust quantiles. This avoids a near-constant confidence target when one
    global error scale fits most voxels.
    """

    targets = torch.zeros_like(local_error)
    batch_size = int(local_error.shape[0])
    q_low = min(max(float(lower_quantile), 0.0), 0.49)
    q_high = min(max(float(upper_quantile), q_low + 0.01), 1.0)
    for batch_index in range(batch_size):
        sample_error = local_error[batch_index]
        sample_mask = mask[batch_index] > 0
        valid_error = sample_error[sample_mask]
        if valid_error.numel() < 16:
            targets[batch_index] = sample_mask.to(dtype=local_error.dtype)
            continue
        valid_error_32 = valid_error.float()
        low = torch.quantile(valid_error_32, q_low).to(dtype=local_error.dtype)
        high = torch.quantile(valid_error_32, q_high).to(dtype=local_error.dtype)
        scale = (high - low).clamp_min(eps)
        normalized_error = ((sample_error - low) / scale).clamp(0.0, 1.0)
        targets[batch_index] = (1.0 - normalized_error) * sample_mask.to(dtype=local_error.dtype)
    return targets.detach()


def confidence_reliability_loss(
    confidence: torch.Tensor | None,
    recon: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    local_kernel_size: int = 7,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Calibrate confidence as local voxel-wise reconstruction reliability.

    The target is derived from detached local reconstruction error. High
    confidence means low local reconstruction error; it is not lesion attention,
    foreground attention, or diagnostic confidence.
    """

    if confidence is None:
        return recon.new_tensor(0.0)
    error = (recon.detach() - target.detach()).abs()
    if valid_mask is not None:
        mask = valid_mask.float()
        if tuple(mask.shape[-3:]) != tuple(error.shape[-3:]):
            mask = F.interpolate(mask, size=error.shape[-3:], mode="nearest")
        mask = mask.to(dtype=error.dtype, device=error.device)
    else:
        mask = torch.ones_like(error)
    kernel_size = max(3, int(local_kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    local_error = _masked_local_mean(error, mask, kernel_size)
    target_confidence = _local_error_reliability_target(
        local_error,
        mask,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        eps=eps,
    )
    denom = mask.sum().clamp_min(1.0)
    return ((confidence - target_confidence).square() * mask).sum() / denom


class Phase2Trainer(BaseTrainer):
    """Phase-2 core loss: Charbonnier reconstruction + SSIM.

    Lesion, lesion-boundary, gate sparsity/TV, and confidence reliability
    terms are optional and disabled by default; switch them on via
    ``training.losses.*_weight`` for stacked ablations.
    """

    def __init__(
        self,
        config: dict[str, Any],
        output_root_override: str | None = None,
        resume_checkpoint: str | None = None,
        resume_output_dir: str | None = None,
    ):
        super().__init__(
            config,
            output_root_override=output_root_override,
            resume_checkpoint=resume_checkpoint,
            resume_output_dir=resume_output_dir,
        )
        self.rec_loss = build_reconstruction_loss(config["training"]["losses"].get("rec_type", "charbonnier"))

    def compute_loss(self, outputs: dict[str, Any], batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        losses = self.config["training"]["losses"]
        recon = outputs["recon_hr"]
        target = batch["target_hr"]
        recon_loss_input, target_loss_input = apply_valid_mask_pair(recon, target, batch.get("valid_mask"))

        # Core terms (always active).
        rec = self.rec_loss(recon_loss_input, target_loss_input)
        ssim_term = ssim_loss(recon_loss_input, target_loss_input)
        total = (
            float(losses.get("rec_weight", 1.0)) * rec
            + float(losses.get("ssim_weight", 0.2)) * ssim_term
        )
        components: dict[str, torch.Tensor] = {"rec": rec, "ssim": ssim_term}

        # Optional stacked-ablation terms (default off).
        lesion_weight = float(losses.get("lesion_weight", 0.0))
        if lesion_weight > 0.0:
            lesion = lesion_reconstruction_loss(recon, target, batch.get("seg_mask"))
            total = total + lesion_weight * lesion
            components["lesion"] = lesion

        edge_weight = float(losses.get("edge_lesion_weight", 0.0))
        if edge_weight > 0.0:
            edge_lesion = lesion_boundary_loss(recon, target, batch.get("seg_mask"))
            total = total + edge_weight * edge_lesion
            components["edge_lesion"] = edge_lesion

        gate_weight = float(losses.get("gate_sparsity_weight", 0.0))
        if gate_weight > 0.0 and outputs.get("gate_maps"):
            gate_sparsity = gate_regularization(outputs["gate_maps"])
            total = total + gate_weight * gate_sparsity
            components["gate_sparsity"] = gate_sparsity

        confidence_weight = float(losses.get("confidence_weight", 0.0))
        if confidence_weight > 0.0:
            confidence_map = outputs.get("confidence_map")
            if confidence_map is None:
                confidence_map = outputs.get("confidence")
            confidence = confidence_reliability_loss(
                confidence_map,
                recon,
                target,
                batch.get("valid_mask"),
                local_kernel_size=int(losses.get("confidence_local_kernel", 7)),
                lower_quantile=float(losses.get("confidence_lower_quantile", 0.05)),
                upper_quantile=float(losses.get("confidence_upper_quantile", 0.95)),
            )
            total = total + confidence_weight * confidence
            components["confidence"] = confidence

        return {"loss": total, **components}




