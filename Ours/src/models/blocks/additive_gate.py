"""Identity-initialized additive gate for the reference projection.

The module implements the first step of the additive fusion ablation: the
plain concatenation projection ``Conv3d(2C -> C, 1)`` is split into
``U = W_T * T`` and ``V = W_R * R`` (plus a single bias ``b``), and a
channel-wise gate ``G = 2 * sigmoid(A)`` modulates the reference projection
only::

    fused = U + G * V + b

The gate descriptor uses dual (average + max) statistics of ``U`` and ``V``
through a shared MLP, following CBAM's channel-attention design but centred on
1 instead of 0.5.  The output layer is zero-initialized, so ``G == 1`` at step
0 and the fusion is numerically identical to plain concatenation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdditiveChannelGate(nn.Module):
    """Channel gate for the reference projection (identity at initialization)."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(channels // 2, 8)
        self.fc1 = nn.Linear(channels * 2, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, channels)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    @staticmethod
    def _masked_avg(feature: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return feature.mean(dim=(2, 3, 4))
        denom = mask.sum(dim=(2, 3, 4)).clamp_min(1.0)
        return (feature * mask).sum(dim=(2, 3, 4)) / denom

    @staticmethod
    def _masked_max(feature: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return feature.amax(dim=(2, 3, 4))
        valid = mask.bool()
        if int(valid.sum().item()) == 0:
            return feature.amax(dim=(2, 3, 4))
        neg = torch.finfo(feature.dtype).min
        filled = feature.masked_fill(~valid.expand_as(feature), neg)
        return filled.amax(dim=(2, 3, 4))

    def _channel_logits(
        self,
        target_proj: torch.Tensor,
        reference_proj: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        z_avg = torch.cat(
            [
                self._masked_avg(target_proj, mask),
                self._masked_avg(reference_proj, mask),
            ],
            dim=1,
        )
        z_max = torch.cat(
            [
                self._masked_max(target_proj, mask),
                self._masked_max(reference_proj, mask),
            ],
            dim=1,
        )
        return self.fc2(self.act(self.fc1(z_avg))) + self.fc2(self.act(self.fc1(z_max)))

    def forward(
        self,
        target_proj: torch.Tensor,
        reference_proj: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self._channel_logits(target_proj, reference_proj, mask)
        gate = 2.0 * torch.sigmoid(logits)
        return gate.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)


class AdditiveSpatialGate(AdditiveChannelGate):
    """Channel gate plus a local 3D spatial offset on the reference projection.

    The spatial branch sees the *un-gated* projections ``[U, V]`` and produces a
    single-channel logit map that is broadcast-added to the channel logits::

        G = 2 * sigmoid(A_c + A_s)

    The spatial output layer is zero-initialized, so ``A_s == 0`` at step 0 and
    this variant starts numerically identical to the channel-only gate (and to
    plain concatenation).
    """

    def __init__(self, channels: int):
        super().__init__(channels)
        hidden = max(channels // 2, 8)
        self.spatial_in = nn.Conv3d(channels * 2, hidden, kernel_size=1)
        self.spatial_dw = nn.Conv3d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.spatial_out = nn.Conv3d(hidden, 1, kernel_size=1)
        nn.init.zeros_(self.spatial_out.weight)
        nn.init.zeros_(self.spatial_out.bias)

    def forward(
        self,
        target_proj: torch.Tensor,
        reference_proj: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self._channel_logits(target_proj, reference_proj, mask)
        spatial = self.spatial_out(
            F.gelu(self.spatial_dw(F.gelu(self.spatial_in(torch.cat([target_proj, reference_proj], dim=1)))))
        )
        gate = 2.0 * torch.sigmoid(logits.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) + spatial)
        if mask is not None:
            gate = gate * mask
        return gate
