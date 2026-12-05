"""Reference-selection adapters for current and future multi-reference workflows."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class ReferenceAdapter(nn.Module):
    """Select the active reference inputs while reserving room for multi-reference fusion."""

    def __init__(self, primary_modality: str, aux_modalities: list[str] | None = None):
        super().__init__()
        self.primary_modality = str(primary_modality)
        self.aux_modalities = [str(item) for item in (aux_modalities or [])]

    def forward(
        self,
        primary_reference_hr: torch.Tensor,
        primary_reference_edge: torch.Tensor,
        aux_reference_hr: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        aux_reference_hr = aux_reference_hr or {}
        available_aux = [modality for modality in self.aux_modalities if modality in aux_reference_hr]
        return {
            "reference_hr": primary_reference_hr,
            "reference_edge": primary_reference_edge,
            "aux_reference_hr": aux_reference_hr,
            "available_aux_modalities": available_aux,
            "primary_modality": self.primary_modality,
        }
