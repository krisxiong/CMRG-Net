"""Metadata-aware decoder with FiLM modulation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks.ds_resblock3d import AnisotropicDSResBlock
from src.models.blocks.metadata_film import MetadataFiLM


class DecoderStage(nn.Module):
    """One decoder stage with upsampling, skip fusion, and FiLM modulation."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        metadata_dim: int,
        metadata_hidden_dim: int = 64,
        dropout: float = 0.0,
        use_metadata_film: bool = True,
    ):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)
        self.merge = nn.Conv3d(out_channels + skip_channels, out_channels, kernel_size=1)
        self.block = AnisotropicDSResBlock(out_channels, dropout=dropout)
        self.film = (
            MetadataFiLM(metadata_dim=metadata_dim, channels=out_channels, hidden_dim=metadata_hidden_dim)
            if use_metadata_film
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor, metadata_vector: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-3:] != skip.shape[-3:]:
            x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        x = self.merge(torch.cat([x, skip], dim=1))
        x = self.block(x)
        if isinstance(self.film, MetadataFiLM):
            return self.film(x, metadata_vector)
        return self.film(x)


class MetadataAwareDecoder(nn.Module):
    """Three-scale decoder that injects metadata at every stage."""

    def __init__(
        self,
        channels: list[int],
        metadata_dim: int,
        metadata_hidden_dim: int = 64,
        dropout: float = 0.0,
        use_metadata_film: bool = True,
    ):
        super().__init__()
        self.stages = nn.ModuleList(
            [
                DecoderStage(
                    channels[2],
                    channels[1],
                    channels[1],
                    metadata_dim=metadata_dim,
                    metadata_hidden_dim=metadata_hidden_dim,
                    dropout=dropout,
                    use_metadata_film=use_metadata_film,
                ),
                DecoderStage(
                    channels[1],
                    channels[0],
                    channels[0],
                    metadata_dim=metadata_dim,
                    metadata_hidden_dim=metadata_hidden_dim,
                    dropout=dropout,
                    use_metadata_film=use_metadata_film,
                ),
            ]
        )

    def forward(self, bottleneck: torch.Tensor, skips: list[torch.Tensor], metadata_vector: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        x = bottleneck
        outputs = [bottleneck]
        for stage, skip in zip(self.stages, reversed(skips[:-1])):
            x = stage(x, skip, metadata_vector)
            outputs.append(x)
        return x, outputs
