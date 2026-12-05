"""Adapters for audited public MRI super-resolution baseline implementations.

The upstream source files remain under ``third_party/baselines`` with their
original repository history.  These thin adapters only translate their tensor
outputs into the frozen Work1 reconstruction contract.
"""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def _load_upstream_module(module_name: str, source_relative_path: str) -> Any:
    """Load a single self-contained upstream module from the vendored snapshot."""
    source_path = PROJECT_ROOT / source_relative_path
    if not source_path.is_file():
        raise RuntimeError(
            f"Required external baseline source is missing: {source_path}. "
            "Restore the tracked third_party/baselines snapshot before using this model."
        )
    spec = importlib.util.spec_from_file_location(module_name, source_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load external baseline module: {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _valid_mask(valid_mask: torch.Tensor | None, target: torch.Tensor) -> torch.Tensor | None:
    if valid_mask is None:
        return None
    mask = (valid_mask > 0).to(dtype=target.dtype, device=target.device)
    if tuple(mask.shape[-3:]) != tuple(target.shape[-3:]):
        mask = F.interpolate(mask, size=target.shape[-3:], mode="nearest")
    return mask


def _outputs(target_lr_interp: torch.Tensor, residual: torch.Tensor, valid_mask: torch.Tensor | None) -> dict[str, Any]:
    mask = _valid_mask(valid_mask, target_lr_interp)
    if mask is not None:
        residual = residual * mask
    recon_hr = target_lr_interp + residual
    confidence = torch.ones_like(recon_hr)
    recon_hr_masked = recon_hr if mask is None else recon_hr * mask
    if mask is not None:
        confidence = confidence * mask
    return {
        "recon_hr": recon_hr,
        "recon_hr_masked": recon_hr_masked,
        "residual": residual,
        "confidence": confidence,
        "confidence_map": confidence,
        "gate_maps": {},
        "features": {},
    }


class ExternalEDSR3D(nn.Module):
    """3D EDSR from the public SuperFormer baseline repository.

    It is a single-modality reconstruction comparator: T1CE, edge, and
    metadata are deliberately ignored.
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        model_cfg = config["model"]
        source = _load_upstream_module(
            "work1_external_edsr3d",
            "third_party/baselines/superformer/models/network_edsr.py",
        )
        n_feats = int(model_cfg.get("baseline_n_feats", 32))
        n_resblocks = int(model_cfg.get("baseline_n_resblocks", 8))
        if n_feats < 8 or n_resblocks < 1:
            raise ValueError("ExternalEDSR3D requires baseline_n_feats >= 8 and baseline_n_resblocks >= 1.")
        conv = source.default_conv
        self.head = nn.Sequential(conv(1, n_feats, 3))
        self.body = nn.Sequential(
            *[source.ResBlock(conv, n_feats, 3, act=nn.ReLU(True), res_scale=0.1) for _ in range(n_resblocks)],
            conv(n_feats, n_feats, 3),
        )
        self.tail = nn.Sequential(conv(n_feats, 1, 3))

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
        shallow = self.head(target_lr_interp)
        prediction = self.tail(self.body(shallow) + shallow)
        return _outputs(target_lr_interp, prediction - target_lr_interp, valid_mask)


class ExternalSuperFormer3D(nn.Module):
    """3D SuperFormer from the authors' public MRI-SR implementation."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        model_cfg = config["model"]
        patch_size = tuple(int(value) for value in config["data"]["patch_size"])
        if len(set(patch_size)) != 1:
            raise ValueError("ExternalSuperFormer3D currently requires cubic data.patch_size.")
        transformer_patch = int(model_cfg.get("baseline_transformer_patch_size", 2))
        if transformer_patch < 1:
            raise ValueError("model.baseline_transformer_patch_size must be positive.")
        if any(size % transformer_patch for size in patch_size):
            raise ValueError(
                "data.patch_size must be divisible by model.baseline_transformer_patch_size "
                f"for SuperFormer, got {patch_size} and {transformer_patch}."
            )
        depths = [int(value) for value in model_cfg.get("baseline_depths", [2, 2, 2])]
        heads = [int(value) for value in model_cfg.get("baseline_num_heads", [2, 2, 2])]
        if len(depths) != len(heads):
            raise ValueError("model.baseline_depths and model.baseline_num_heads must have the same length.")
        source = _load_upstream_module(
            "work1_external_superformer3d",
            "third_party/baselines/superformer/models/SuperFormer.py",
        )
        self.backbone = source.SuperFormer(
            upscale=1,
            patch_size=transformer_patch,
            in_chans=1,
            img_size=patch_size[0],
            window_size=int(model_cfg.get("baseline_window_size", 4)),
            img_range=1.0,
            depths=depths,
            embed_dim=int(model_cfg.get("baseline_embed_dim", 48)),
            num_heads=heads,
            mlp_ratio=float(model_cfg.get("baseline_mlp_ratio", 2.0)),
            upsampler=None,
            resi_connection=str(model_cfg.get("baseline_resi_connection", "1conv")),
            ape=False,
            rpb=True,
            output_type="direct",
            num_feat=int(model_cfg.get("baseline_num_feat", 32)),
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
        del reference_hr, reference_edge, metadata_vector, aux_reference_hr
        prediction = self.backbone(target_lr_interp)
        return _outputs(target_lr_interp, prediction - target_lr_interp, valid_mask)
