"""Anisotropic depthwise-separable residual block for 3D restoration."""

from __future__ import annotations

import torch
import torch.nn as nn


def _group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class AnisotropicDSResBlock(nn.Module):
    """Residual block using in-plane and through-plane depthwise convolutions."""

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        groups = _group_count(channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.dw_xy = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=channels)
        self.dw_z = nn.Conv3d(channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=channels)
        self.pw1 = nn.Conv3d(channels, channels, kernel_size=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.dw_xy_2 = nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=channels)
        self.dw_z_2 = nn.Conv3d(channels, channels, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=channels)
        self.pw2 = nn.Conv3d(channels, channels, kernel_size=1)
        self.act = nn.GELU()
        self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.norm1(x)
        out = self.act(self.dw_xy(out) + self.dw_z(out))
        out = self.pw1(out)
        out = self.norm2(out)
        out = self.act(self.dw_xy_2(out) + self.dw_z_2(out))
        out = self.dropout(self.pw2(out))
        return residual + out
