"""Inference protocols for full-volume Work1 reconstruction.

MONAI owns sliding-window tiling and weighted blending. Work1 only adapts the
model's semantic multi-input protocol to MONAI's tensor predictor API.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F
from monai.inferers import sliding_window_inference


ForwardFn = Callable[[dict[str, Any]], dict[str, Any]]


def forward_reconstruction_model(model: torch.nn.Module, batch: dict[str, Any]) -> dict[str, Any]:
    """Call the Work1 reconstruction model with the canonical input protocol."""

    return model(
        target_lr_interp=batch["target_lr_interp"],
        reference_hr=batch["reference_hr"],
        reference_edge=batch["reference_edge"],
        metadata_vector=batch["metadata_vector"],
        aux_reference_hr=batch.get("aux_reference_hr", {}),
        valid_mask=batch.get("valid_mask"),
    )


def resolve_inference_cfg(config: dict[str, Any]) -> dict[str, Any]:
    """Return the configured reconstruction inference options."""

    return dict(config.get("evaluation", {}).get("inference", {}) or {})


def resolve_inference_mode(config: dict[str, Any], *, allow_patch: bool = True) -> str:
    """Resolve and validate the configured inference mode."""

    mode = str(config.get("evaluation", {}).get("inference_mode", "") or "").lower()
    if not mode:
        mode = str(resolve_inference_cfg(config).get("mode", "sliding_window")).lower()
    aliases = {
        "sliding": "sliding_window",
        "sw": "sliding_window",
        "full": "full_volume",
        "full-volume": "full_volume",
        "full_volume_forward": "full_volume",
        "single_patch": "patch",
    }
    mode = aliases.get(mode, mode)
    allowed = {"sliding_window", "full_volume", "patch"} if allow_patch else {"sliding_window", "full_volume"}
    if mode not in allowed:
        raise ValueError(f"Unsupported evaluation inference_mode: {mode}. Allowed: {sorted(allowed)}")
    return mode


def reduced_gate_tensor(gate_dict: dict[str, torch.Tensor], spatial_size: tuple[int, int, int]) -> torch.Tensor:
    """Collapse CMRG channel and spatial gates to one full-resolution gate channel."""

    spatial = gate_dict["spatial_gate"].float()
    channel = gate_dict["channel_gate"].float().mean(dim=1, keepdim=True)
    reduced = spatial * channel
    if tuple(reduced.shape[-3:]) != tuple(spatial_size):
        reduced = F.interpolate(reduced, size=spatial_size, mode="trilinear", align_corners=False)
    return reduced


def gate_scales_from_config(config: dict[str, Any]) -> list[str]:
    """Return the configured CMRG scale names for optional debug gate aggregation."""

    cfg = resolve_inference_cfg(config)
    if not bool(cfg.get("save_gate_maps", True)):
        return []
    visualization_cfg = dict(config.get("visualization", {}) or {})
    gate_mode = str(visualization_cfg.get("gate_mode", "fixed_patch")).lower()
    wants_stitched_gate = gate_mode in {"sliding", "sliding_window", "sliding_window_debug"} or bool(
        visualization_cfg.get("save_sliding_window_gate_debug", False)
    )
    if not wants_stitched_gate:
        return []
    num_scales = len(config.get("model", {}).get("channel_multipliers", [1, 2, 3]))
    return [f"scale{index}" for index in range(1, num_scales + 1)]


def pack_reconstruction_outputs(outputs: dict[str, Any], gate_scales: list[str]) -> torch.Tensor:
    """Pack model outputs into channels so MONAI can blend them consistently."""

    spatial_size = tuple(int(dim) for dim in outputs["recon_hr"].shape[-3:])
    confidence = outputs.get("confidence_map", outputs.get("confidence"))
    if confidence is None:
        confidence = torch.ones_like(outputs["recon_hr"])
    packed = [outputs["recon_hr"].float(), outputs["residual"].float(), confidence.float()]
    for scale_name in gate_scales:
        gate_dict = outputs.get("gate_maps", {}).get(scale_name)
        if gate_dict is None:
            packed.append(torch.zeros_like(outputs["recon_hr"], dtype=torch.float32))
        else:
            packed.append(reduced_gate_tensor(gate_dict, spatial_size))
    return torch.cat(packed, dim=1)


def unpack_reconstruction_outputs(packed: torch.Tensor, gate_scales: list[str]) -> dict[str, Any]:
    """Unpack blended output channels into the standard reconstruction protocol."""

    outputs: dict[str, Any] = {
        "recon_hr": packed[:, 0:1],
        "residual": packed[:, 1:2],
        "confidence": packed[:, 2:3],
        "confidence_map": packed[:, 2:3],
        "gate_maps": {},
        "features": {},
    }
    for index, scale_name in enumerate(gate_scales, start=3):
        spatial_gate = packed[:, index : index + 1]
        outputs["gate_maps"][scale_name] = {
            "spatial_gate": spatial_gate,
            "channel_gate": torch.ones(
                spatial_gate.shape[0],
                1,
                1,
                1,
                1,
                device=spatial_gate.device,
                dtype=spatial_gate.dtype,
            ),
        }
    return outputs


def _as_roi_size(raw_size: Any, spatial_shape: tuple[int, int, int]) -> tuple[int, int, int]:
    """Normalize config roi_size/patch_size to a bounded 3D tuple."""

    if isinstance(raw_size, int):
        values = (raw_size, raw_size, raw_size)
    else:
        values = tuple(int(size) for size in raw_size)
    if len(values) != 3:
        raise ValueError(f"Expected a 3D roi_size, got {values}")
    return tuple(min(int(size), dim) for size, dim in zip(values, spatial_shape))


def _pack_model_inputs(batch: dict[str, Any]) -> tuple[torch.Tensor, list[str]]:
    """Pack spatial model inputs into a MONAI-compatible BCHWD tensor."""

    target = batch["target_lr_interp"]
    valid_mask = batch.get("valid_mask")
    if valid_mask is None:
        valid_mask = torch.ones_like(target)
    aux_reference_hr = batch.get("aux_reference_hr", {}) or {}
    aux_modalities = sorted(aux_reference_hr)
    channels = [
        target,
        batch["reference_hr"],
        batch["reference_edge"],
        valid_mask,
        *[aux_reference_hr[modality] for modality in aux_modalities],
    ]
    return torch.cat(channels, dim=1), aux_modalities


def _unpack_model_inputs(
    packed_window: torch.Tensor,
    *,
    metadata_vector: torch.Tensor,
    aux_modalities: list[str],
) -> dict[str, Any]:
    """Restore Work1 semantic input fields inside MONAI's predictor callback."""

    batch_size = int(packed_window.shape[0])
    cursor = 0
    target_lr_interp = packed_window[:, cursor : cursor + 1]
    cursor += 1
    reference_hr = packed_window[:, cursor : cursor + 1]
    cursor += 1
    reference_edge = packed_window[:, cursor : cursor + 1]
    cursor += 1
    valid_mask = packed_window[:, cursor : cursor + 1]
    cursor += 1
    aux_reference_hr = {}
    for modality in aux_modalities:
        aux_reference_hr[modality] = packed_window[:, cursor : cursor + 1]
        cursor += 1
    return {
        "target_lr_interp": target_lr_interp,
        "reference_hr": reference_hr,
        "reference_edge": reference_edge,
        "valid_mask": valid_mask,
        "aux_reference_hr": aux_reference_hr,
        "metadata_vector": metadata_vector.expand(batch_size, -1),
    }


def run_sliding_window_reconstruction(
    batch: dict[str, Any],
    config: dict[str, Any],
    forward_fn: ForwardFn,
) -> dict[str, Any]:
    """Run full-volume inference with MONAI sliding-window blending.

    MONAI handles window traversal, padding, overlap, sw_batch_size and blend
    weights. The predictor only maps packed spatial channels back to the
    Work1 model's named inputs.
    """

    cfg = resolve_inference_cfg(config)
    if int(batch["target_lr_interp"].shape[0]) != 1:
        raise ValueError("Sliding-window reconstruction expects batch_size=1.")
    spatial_shape = tuple(int(dim) for dim in batch["target_lr_interp"].shape[-3:])
    raw_roi_size = cfg.get("roi_size") or config["data"].get("patch_size", spatial_shape)
    roi_size = _as_roi_size(raw_roi_size, spatial_shape)
    overlap = float(cfg.get("overlap", 0.5))
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"evaluation.inference.overlap must be in [0, 1), got {overlap}")
    sw_batch_size = max(1, int(cfg.get("sw_batch_size", 1)))
    blend_mode = str(cfg.get("blend_mode", "gaussian")).lower()
    if blend_mode not in {"gaussian", "constant"}:
        raise ValueError(f"Unsupported sliding-window blend_mode={blend_mode}. Use gaussian or constant.")
    sigma_scale = float(cfg.get("sigma_scale", 0.125))
    gate_scales = gate_scales_from_config(config)
    packed_inputs, aux_modalities = _pack_model_inputs(batch)
    metadata_vector = batch["metadata_vector"]

    def predictor(packed_window: torch.Tensor) -> torch.Tensor:
        window_batch = _unpack_model_inputs(
            packed_window,
            metadata_vector=metadata_vector,
            aux_modalities=aux_modalities,
        )
        return pack_reconstruction_outputs(forward_fn(window_batch), gate_scales)

    packed_outputs = sliding_window_inference(
        inputs=packed_inputs,
        roi_size=roi_size,
        sw_batch_size=sw_batch_size,
        predictor=predictor,
        overlap=overlap,
        mode=blend_mode,
        sigma_scale=sigma_scale,
        sw_device=packed_inputs.device,
        device=packed_inputs.device,
        progress=bool(cfg.get("progress", False)),
    )
    outputs = unpack_reconstruction_outputs(packed_outputs, gate_scales)
    outputs["features"]["inference"] = {
        "mode": "sliding_window",
        "backend": "monai.sliding_window_inference",
        "roi_size": roi_size,
        "overlap": overlap,
        "sw_batch_size": sw_batch_size,
        "blend_mode": blend_mode,
        "sigma_scale": sigma_scale,
        "input_protocol": "packed_multi_input_predictor",
        "packed_input_channels": int(packed_inputs.shape[1]),
        "aux_reference_modalities": list(aux_modalities),
    }
    return outputs
