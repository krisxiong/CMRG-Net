"""Target and reference encoders for CMRG."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.blocks.ds_resblock3d import AnisotropicDSResBlock


class EncoderStage(nn.Module):
    """One resolution stage with optional anisotropic downsampling."""

    def __init__(self, in_channels: int, out_channels: int, stride: tuple[int, int, int], num_blocks: int, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.blocks = nn.Sequential(*[AnisotropicDSResBlock(out_channels, dropout=dropout) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.proj(x))


class PyramidEncoder(nn.Module):
    """Three-scale encoder that preserves z-resolution in early stages."""

    def __init__(
        self,
        in_channels: int,
        channels: list[int],
        num_blocks_per_scale: list[int],
        dropout: float = 0.0,
    ):
        super().__init__()
        strides = [(1, 1, 1), (1, 2, 2), (2, 2, 2)]
        stages = []
        current_channels = in_channels
        for out_channels, blocks, stride in zip(channels, num_blocks_per_scale, strides):
            stages.append(EncoderStage(current_channels, out_channels, stride=stride, num_blocks=blocks, dropout=dropout))
            current_channels = out_channels
        self.stages = nn.ModuleList(stages)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features: list[torch.Tensor] = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features
