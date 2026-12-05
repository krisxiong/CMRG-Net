"""Metadata-conditioned FiLM modulation."""

from __future__ import annotations

import torch
import torch.nn as nn


class MetadataFiLM(nn.Module):
    """Generate per-channel affine modulation from metadata vectors."""

    def __init__(self, metadata_dim: int, channels: int, hidden_dim: int = 64):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("MetadataFiLM hidden_dim must be positive.")
        self.net = nn.Sequential(
            nn.Linear(metadata_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, channels * 2),
        )

    def forward(self, x: torch.Tensor, metadata_vector: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.net(metadata_vector).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return x * (1.0 + gamma) + beta
