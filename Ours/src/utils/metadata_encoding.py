"""Normalization and encoding utilities for acquisition metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from src.utils.io import load_json, save_json


METADATA_KEYS = ["spacing_x", "spacing_y", "spacing_z", "thickness", "has_gap"]


@dataclass
class MetadataNormalizer:
    """Normalize metadata vectors with persisted statistics."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, rows: Iterable[dict[str, float]]) -> "MetadataNormalizer":
        """Fit mean and std statistics from metadata rows."""

        array = np.asarray([[float(row[key]) for key in METADATA_KEYS] for row in rows], dtype=np.float32)
        if array.size == 0:
            mean = np.zeros(len(METADATA_KEYS), dtype=np.float32)
            std = np.ones(len(METADATA_KEYS), dtype=np.float32)
        else:
            mean = array.mean(axis=0)
            std = array.std(axis=0)
            std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean, std=std)

    @classmethod
    def from_file(cls, path: str | Path) -> "MetadataNormalizer":
        """Load normalization statistics from JSON."""

        payload = load_json(path)
        if payload is None:
            raise FileNotFoundError(f"Metadata stats not found: {path}")
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
        )

    def to_file(self, path: str | Path) -> None:
        """Save normalization statistics to JSON."""

        save_json(
            {"keys": METADATA_KEYS, "mean": self.mean.tolist(), "std": self.std.tolist()},
            path,
        )

    def encode(self, row: dict[str, float]) -> np.ndarray:
        """Normalize one metadata row into a vector."""

        values = np.asarray([float(row[key]) for key in METADATA_KEYS], dtype=np.float32)
        return (values - self.mean) / self.std
