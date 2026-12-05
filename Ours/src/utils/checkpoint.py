"""Checkpoint management helpers."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import torch

from src.utils.io import ensure_dir


def _backup_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".bak")


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    """Persist a checkpoint dictionary to disk atomically."""

    path = Path(path)
    ensure_dir(path.parent)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    backup_path = _backup_path(path)
    if tmp_path.exists():
        tmp_path.unlink()
    torch.save(state, tmp_path)
    if path.exists():
        shutil.copy2(path, backup_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint from disk, falling back to the previous backup if needed."""

    path = Path(path)
    candidates = [path, _backup_path(path)]
    last_error: Exception | None = None
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            return torch.load(candidate, map_location=map_location, weights_only=False)
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        raise RuntimeError(f"Failed to load checkpoint from {path} or its backup.") from last_error
    raise FileNotFoundError(f"Checkpoint not found: {path}")
