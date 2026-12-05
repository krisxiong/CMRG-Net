"""Regularization terms for CMRG gate maps."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def gate_regularization(gate_maps: dict[str, dict[str, torch.Tensor]]) -> torch.Tensor:
    """Encourage sparse and smooth spatial gating."""

    total = None
    for gates in gate_maps.values():
        spatial = gates["spatial_gate"].float()
        sparsity = spatial.mean()
        tv_d = torch.abs(spatial[:, :, 1:] - spatial[:, :, :-1]).mean()
        tv_h = torch.abs(spatial[:, :, :, 1:] - spatial[:, :, :, :-1]).mean()
        tv_w = torch.abs(spatial[:, :, :, :, 1:] - spatial[:, :, :, :, :-1]).mean()
        term = sparsity + 0.5 * (tv_d + tv_h + tv_w)
        total = term if total is None else total + term
    if total is None:
        return torch.tensor(0.0)
    return total / max(len(gate_maps), 1)


def _normalize_attention_target(target: torch.Tensor) -> torch.Tensor:
    """Normalize a non-negative attention target per case."""

    target = torch.clamp(target, min=0.0)
    denom = target.amax(dim=(2, 3, 4), keepdim=True).clamp_min(1e-6)
    return torch.clamp(target / denom, 0.0, 1.0)


def _weighted_mean(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Return a stable weighted mean for spatial gate supervision."""

    return (values * weights).sum() / weights.sum().clamp_min(1e-6)


def _internal_negative_target(target: torch.Tensor, foreground: torch.Tensor) -> torch.Tensor:
    """Build a brain-internal non-target region for gate contrast.

    The gate should not be high over the entire valid anatomy. Using only
    outside-brain background as the negative region lets spatial gates become
    uniform inside the brain. This mask keeps the comparison inside the valid
    foreground so edge/lesion gates learn localized structure.
    """

    target_support = (target > 0.05).to(target.dtype)
    negative = foreground * (1.0 - target_support)
    if float(negative.sum().detach().cpu()) <= 0.0:
        negative = foreground
    return negative.detach()


def gate_anatomy_regularization(
    gate_maps: dict[str, dict[str, torch.Tensor]],
    reference_edge: torch.Tensor,
    seg_mask: torch.Tensor | None = None,
    foreground_mask: torch.Tensor | None = None,
    margin: float = 0.15,
    scale_weights: dict[str, float] | None = None,
    anatomy_gate_target: str = "effective",
) -> dict[str, torch.Tensor]:
    """Encourage spatial gates to focus on internal edges and lesions.

    This loss does not change the network architecture. It only gives the
    existing CMRG spatial gates a weak anatomical prior: be high around
    informative reference structures and annotated lesions, and avoid staying
    high outside the valid anatomy foreground. When ``foreground_mask`` is
    available, low-edge brain tissue is not treated as background.
    """

    if anatomy_gate_target not in {"effective", "spatial"}:
        raise ValueError(
            "anatomy_gate_target must be 'effective' or 'spatial', "
            f"got {anatomy_gate_target!r}."
        )

    edge_total = None
    lesion_total = None
    background_total = None
    foreground_total = None
    valid_scales = 0
    weight_total = 0.0
    for scale_name, gates in gate_maps.items():
        scale_weight = float((scale_weights or {}).get(scale_name, 1.0))
        if scale_weight <= 0:
            continue
        spatial = gates["spatial_gate"].float()
        if anatomy_gate_target == "spatial":
            # Edge and lesion maps are spatial targets. Supervising the
            # product with the global channel coefficient can reward a
            # saturated channel gate instead of localized spatial selection.
            effective_gate = spatial
        else:
            channel = gates.get("channel_gate")
            if channel is not None:
                channel_mean = channel.float().mean(dim=1, keepdim=True)
                effective_gate = spatial * channel_mean
            else:
                effective_gate = spatial
        edge = F.interpolate(reference_edge.float(), size=spatial.shape[-3:], mode="trilinear", align_corners=False)
        edge = _normalize_attention_target(edge).detach()

        if foreground_mask is not None:
            foreground = F.interpolate(
                (foreground_mask > 0).float(),
                size=spatial.shape[-3:],
                mode="nearest",
            ).to(spatial.dtype)
            foreground = foreground.detach()
        else:
            # Never infer anatomy/background from edge magnitude. When no valid
            # mask is provided, fall back to "all voxels are valid anatomy" so
            # low-gradient tissue is not mislabeled as background.
            foreground = torch.ones_like(spatial)

        edge_target = edge * foreground
        edge_negative = _internal_negative_target(edge_target, foreground)
        edge_gate_mean = _weighted_mean(effective_gate, edge_target)
        edge_negative_mean = _weighted_mean(effective_gate, edge_negative)

        background = (foreground < 0.5).to(spatial.dtype).detach()
        foreground_gate_mean = _weighted_mean(effective_gate, foreground)
        background_gate_mean = (
            _weighted_mean(effective_gate, background)
            if bool(background.any())
            else torch.zeros((), device=spatial.device, dtype=spatial.dtype)
        )
        edge_term = (
            (1.0 - edge_gate_mean)
            + F.relu(spatial.new_tensor(margin) + edge_negative_mean - edge_gate_mean)
            + 0.5 * edge_negative_mean
        )
        background_term = edge_negative_mean
        foreground_term = F.relu(spatial.new_tensor(margin) + background_gate_mean - foreground_gate_mean)

        if seg_mask is not None:
            lesion = F.interpolate(seg_mask.float(), size=spatial.shape[-3:], mode="trilinear", align_corners=False)
            lesion = _normalize_attention_target(lesion).detach() * foreground
            if float(lesion.sum().detach().cpu()) <= 1e-6:
                lesion_term = torch.zeros((), device=spatial.device, dtype=spatial.dtype)
            else:
                lesion_negative = _internal_negative_target(lesion, foreground)
                lesion_gate_mean = _weighted_mean(effective_gate, lesion)
                lesion_negative_mean = _weighted_mean(effective_gate, lesion_negative)
                lesion_term = (
                    (1.0 - lesion_gate_mean)
                    + F.relu(spatial.new_tensor(margin) + lesion_negative_mean - lesion_gate_mean)
                    + 0.5 * lesion_negative_mean
                )
        else:
            lesion_term = torch.zeros((), device=spatial.device, dtype=spatial.dtype)

        edge_term = edge_term * scale_weight
        lesion_term = lesion_term * scale_weight
        background_term = background_term * scale_weight
        foreground_term = foreground_term * scale_weight
        edge_total = edge_term if edge_total is None else edge_total + edge_term
        lesion_total = lesion_term if lesion_total is None else lesion_total + lesion_term
        background_total = background_term if background_total is None else background_total + background_term
        foreground_total = foreground_term if foreground_total is None else foreground_total + foreground_term
        valid_scales += 1
        weight_total += scale_weight

    if valid_scales == 0 or weight_total <= 0:
        zero = reference_edge.new_tensor(0.0)
        return {"gate_edge": zero, "gate_lesion": zero, "gate_background": zero, "gate_foreground": zero}
    return {
        "gate_edge": edge_total / weight_total,
        "gate_lesion": lesion_total / weight_total,
        "gate_background": background_total / weight_total,
        "gate_foreground": foreground_total / weight_total,
    }
