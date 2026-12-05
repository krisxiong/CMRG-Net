"""Mixed precision helpers."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch


def resolve_amp_dtype(name: str) -> torch.dtype:
    """Resolve the configured CUDA autocast dtype with explicit validation."""

    normalized = str(name).strip().lower()
    aliases = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized not in aliases:
        raise ValueError(f"Unsupported runtime.amp_dtype={name!r}. Expected float16 or bfloat16.")
    return aliases[normalized]


def autocast_context(device: str, enabled: bool, dtype: str = "float16"):
    """Return the appropriate autocast context for the current device."""

    if not enabled or device == "cpu":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=resolve_amp_dtype(dtype), enabled=True)


def build_grad_scaler(enabled: bool, init_scale: float = 1024.0, dtype: str = "float16") -> Any:
    """Create a gradient scaler only for float16 AMP training."""

    scaler_enabled = bool(enabled) and resolve_amp_dtype(dtype) == torch.float16

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=scaler_enabled, init_scale=init_scale)
    return torch.cuda.amp.GradScaler(enabled=scaler_enabled, init_scale=init_scale)
