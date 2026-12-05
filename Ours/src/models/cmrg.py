"""CMRG model definition (Cross Modal Reference-Guide).

Fusion variants (``model.fusion_type``):
  addcs        CMRG / CMCS: cross-modal channel-spatial gated reference (main method)
  addc         ablation: channel gate only
  concat       ablation: plain 1x1x1 concatenation projection
  target_only  ablation: no reference branch at all
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks.additive_gate import AdditiveChannelGate, AdditiveSpatialGate
from src.models.blocks.decoder import MetadataAwareDecoder
from src.models.blocks.ds_resblock3d import AnisotropicDSResBlock
from src.models.blocks.encoder import PyramidEncoder
from src.models.blocks.reference_adapter import ReferenceAdapter
from src.models.blocks.window_attn3d import WindowAttn3D
from src.models.external_baselines import ExternalEDSR3D, ExternalSuperFormer3D
from src.models.monai_baselines import InterpolationBaseline, MonaiResidualSegResNet
from src.utils.config import resolve_aux_reference_modalities, resolve_primary_reference_modality

FUSION_TYPES = ("addcs", "addc", "concat", "target_only")


class CMRGNet(nn.Module):
    """Reference-guided anisotropic 3D super-resolution network."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config
        model_cfg = config["model"]
        data_cfg = config["data"]
        base_channels = int(model_cfg["base_channels"])
        multipliers = [int(m) for m in model_cfg["channel_multipliers"]]
        self.channels = [base_channels * mult for mult in multipliers]
        self.fusion_type = str(model_cfg.get("fusion_type", "addcs")).lower()
        if self.fusion_type not in FUSION_TYPES:
            raise ValueError(
                f"Unsupported model.fusion_type={self.fusion_type!r}. Expected one of {FUSION_TYPES}."
            )
        self.use_reference = bool(model_cfg.get("use_reference", data_cfg.get("use_reference", True))
                                  and self.fusion_type != "target_only")
        self.reference_input_mode = str(model_cfg.get("reference_input_mode", "image_edge")).lower()
        if self.reference_input_mode not in {"image_edge", "edge_only"}:
            raise ValueError(
                "Unsupported model.reference_input_mode="
                f"{self.reference_input_mode!r}. Expected 'image_edge' or 'edge_only'."
            )
        self.use_valid_mask = bool(model_cfg.get("use_valid_mask", True))
        self.use_metadata_film = bool(model_cfg.get("use_metadata_film", True))
        self.foreground_threshold = float(
            config.get("training", {}).get("losses", {}).get("foreground_threshold", 1e-6)
        )
        self.reference_adapter = ReferenceAdapter(
            primary_modality=resolve_primary_reference_modality(data_cfg),
            aux_modalities=resolve_aux_reference_modalities(data_cfg),
        )

        self.target_encoder = PyramidEncoder(
            in_channels=int(model_cfg.get("in_channels", 1)),
            channels=self.channels,
            num_blocks_per_scale=list(model_cfg["num_blocks_per_scale"]),
            dropout=float(model_cfg.get("dropout", 0.0)),
        )
        self.reference_encoder = PyramidEncoder(
            in_channels=2,
            channels=self.channels,
            num_blocks_per_scale=list(model_cfg["num_blocks_per_scale"]),
            dropout=float(model_cfg.get("dropout", 0.0)),
        )
        self.concat_fusion_blocks = nn.ModuleList(
            [nn.Conv3d(channels * 2, channels, kernel_size=1) for channels in self.channels]
        )
        # Additive ablation: the concatenation projection is split into
        # ``W_T * T + W_R * R + b`` and only the reference term is gated.
        self.additive_target_proj = None
        self.additive_reference_proj = None
        self.additive_bias = None
        self.additive_channel_gates = None
        if self.fusion_type in {"addc", "addcs"}:
            self.additive_target_proj = nn.ModuleList(
                [nn.Conv3d(channels, channels, kernel_size=1, bias=False) for channels in self.channels]
            )
            self.additive_reference_proj = nn.ModuleList(
                [nn.Conv3d(channels, channels, kernel_size=1, bias=False) for channels in self.channels]
            )
            self.additive_bias = nn.ParameterList(
                [nn.Parameter(torch.zeros(channels)) for channels in self.channels]
            )
            gate_class = AdditiveSpatialGate if self.fusion_type == "addcs" else AdditiveChannelGate
            self.additive_channel_gates = nn.ModuleList(
                [gate_class(channels) for channels in self.channels]
            )
        self.bottleneck = WindowAttn3D(
            dim=self.channels[-1],
            heads=int(model_cfg.get("bottleneck_heads", 4)),
            dim_head=int(
                model_cfg.get(
                    "bottleneck_dim_head",
                    self.channels[-1] // max(1, int(model_cfg.get("bottleneck_heads", 4))),
                )
            ),
            window_size=tuple(model_cfg.get("window_size", [2, 4, 4])),
        )
        self.decoder = MetadataAwareDecoder(
            channels=self.channels,
            metadata_dim=int(model_cfg.get("metadata_dim", 5)),
            metadata_hidden_dim=int(model_cfg.get("metadata_film_hidden_dim", 64)),
            dropout=float(model_cfg.get("dropout", 0.0)),
            use_metadata_film=self.use_metadata_film,
        )
        self.refine = AnisotropicDSResBlock(self.channels[0], dropout=float(model_cfg.get("dropout", 0.0)))
        self.residual_head = nn.Conv3d(self.channels[0], 1, kernel_size=1)

    def _empty_gate(self, feature: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, channels, depth, height, width = feature.shape
        return {
            "channel_gate": torch.zeros(batch, channels, 1, 1, 1, device=feature.device, dtype=feature.dtype),
            "spatial_gate": torch.zeros(batch, 1, depth, height, width, device=feature.device, dtype=feature.dtype),
        }

    def _valid_mask(
        self,
        target_lr_interp: torch.Tensor,
        reference_hr: torch.Tensor | None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Build an anatomy-valid mask for masked fusion and output suppression."""

        if not self.use_valid_mask:
            return None
        if valid_mask is not None:
            mask = valid_mask.float()
            if tuple(mask.shape[-3:]) != tuple(target_lr_interp.shape[-3:]):
                mask = F.interpolate(mask, size=target_lr_interp.shape[-3:], mode="nearest")
            return (mask > 0).to(dtype=target_lr_interp.dtype)
        mask = target_lr_interp.abs() > self.foreground_threshold
        if reference_hr is not None:
            mask = mask | (reference_hr.abs() > self.foreground_threshold)
        return mask.to(dtype=target_lr_interp.dtype)

    def forward(
        self,
        target_lr_interp: torch.Tensor,
        reference_hr: torch.Tensor | None,
        reference_edge: torch.Tensor | None,
        metadata_vector: torch.Tensor,
        aux_reference_hr: dict[str, torch.Tensor] | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if not self.use_reference or reference_hr is None:
            reference_hr = torch.zeros_like(target_lr_interp)
        if not self.use_reference or reference_edge is None:
            reference_edge = torch.zeros_like(target_lr_interp)

        reference_payload = self.reference_adapter(
            primary_reference_hr=reference_hr,
            primary_reference_edge=reference_edge,
            aux_reference_hr=aux_reference_hr,
        )
        active_reference_hr = reference_payload["reference_hr"]
        active_reference_edge = reference_payload["reference_edge"]
        if self.reference_input_mode == "edge_only":
            active_reference_hr = torch.zeros_like(active_reference_hr)
        valid_mask = self._valid_mask(target_lr_interp, active_reference_hr, valid_mask=valid_mask)

        target_feats = self.target_encoder(target_lr_interp)
        reference_input = torch.cat([active_reference_hr, active_reference_edge], dim=1)
        reference_feats = self.reference_encoder(reference_input)

        fused_feats: list[torch.Tensor | None] = [None] * len(target_feats)
        gate_maps: dict[str, dict[str, torch.Tensor]] = {}
        for scale_index in reversed(range(len(target_feats))):
            target_feat = target_feats[scale_index]
            reference_feat = reference_feats[scale_index]
            concat_fusion = self.concat_fusion_blocks[scale_index]
            scale_name = f"scale{scale_index + 1}"
            if self.use_reference and self.fusion_type == "concat":
                fused = concat_fusion(torch.cat([target_feat, reference_feat], dim=1))
                if valid_mask is not None:
                    mask = F.interpolate(valid_mask.float(), size=target_feat.shape[-3:], mode="nearest")
                    fused = fused * mask.to(dtype=fused.dtype)
                gates = self._empty_gate(target_feat)
            elif self.use_reference and self.fusion_type in {"addc", "addcs"}:
                gate_mask = None
                if valid_mask is not None:
                    gate_mask = valid_mask.float()
                    if tuple(gate_mask.shape[-3:]) != tuple(target_feat.shape[-3:]):
                        gate_mask = F.interpolate(
                            gate_mask, size=target_feat.shape[-3:], mode="nearest"
                        )
                target_proj = self.additive_target_proj[scale_index](target_feat)
                reference_proj = self.additive_reference_proj[scale_index](reference_feat)
                gate = self.additive_channel_gates[scale_index](target_proj, reference_proj, gate_mask)
                fused = (
                    target_proj
                    + gate * reference_proj
                    + self.additive_bias[scale_index].view(1, -1, 1, 1, 1)
                )
                if gate_mask is not None:
                    fused = fused * gate_mask.to(dtype=fused.dtype)
                if gate.shape[-1] > 1:
                    channel_gate = gate.mean(dim=(2, 3, 4), keepdim=True)
                    spatial_gate = gate.mean(dim=1, keepdim=True)
                else:
                    channel_gate = gate
                    spatial_gate = torch.ones_like(target_feat[:, :1])
                gates = {"channel_gate": channel_gate, "spatial_gate": spatial_gate}
            elif self.use_reference:
                fused = target_feat + reference_feat
                gates = self._empty_gate(target_feat)
            else:
                fused = target_feat
                gates = self._empty_gate(target_feat)
            fused_feats[scale_index] = fused
            gate_maps[scale_name] = gates
        fused_feats = [feat for feat in fused_feats if feat is not None]
        bottleneck_feat = self.bottleneck(fused_feats[-1])
        decoded, decoder_feats = self.decoder(bottleneck_feat, fused_feats, metadata_vector)
        decoded = self.refine(decoded)
        residual = self.residual_head(decoded)
        if valid_mask is not None:
            residual = residual * valid_mask
        recon_hr = target_lr_interp + residual
        if valid_mask is not None:
            recon_hr_masked = recon_hr * valid_mask
        else:
            recon_hr_masked = recon_hr
        return {
            "recon_hr": recon_hr,
            "recon_hr_masked": recon_hr_masked,
            "residual": residual,
            "gate_maps": gate_maps,
            "features": {
                "target": {f"scale{idx+1}": feat for idx, feat in enumerate(target_feats)},
                "reference": {f"scale{idx+1}": feat for idx, feat in enumerate(reference_feats)},
                "fused": {f"scale{idx+1}": feat for idx, feat in enumerate(fused_feats)},
                "decoder": {f"stage{idx}": feat for idx, feat in enumerate(decoder_feats)},
                "bottleneck": bottleneck_feat,
                "valid_mask": valid_mask,
                "reference_adapter": {
                    "primary_modality": reference_payload["primary_modality"],
                    "available_aux_modalities": reference_payload["available_aux_modalities"],
                },
            },
        }


def build_model(config: dict[str, Any]) -> nn.Module:
    """Instantiate the requested model from config."""

    model_name = config["model"]["name"].lower()
    if model_name in {"cmrg", "cmrg_lite"}:
        return CMRGNet(config)
    if model_name == "monai_seg_resnet":
        return MonaiResidualSegResNet(config)
    if model_name == "interpolation":
        return InterpolationBaseline(config)
    if model_name == "external_edsr3d":
        return ExternalEDSR3D(config)
    if model_name == "external_superformer3d":
        return ExternalSuperFormer3D(config)
    raise ValueError(f"Unsupported model name: {config['model']['name']}")
