"""Experiment logging utilities for CSV and TensorBoard outputs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from torch.utils.tensorboard import SummaryWriter

from src.utils.io import ensure_dir


class CSVLogger:
    """Append-only CSV logger with stable column ordering."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        ensure_dir(self.path.parent)
        self._fieldnames: list[str] | None = None
        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open('r', encoding='utf-8', newline='') as handle:
                header = handle.readline().strip()
            if header:
                self._fieldnames = header.split(',')

    def _expand_fieldnames(self, row: dict[str, Any]) -> None:
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
            return
        missing = [key for key in row.keys() if key not in self._fieldnames]
        if not missing:
            return
        old_fieldnames = list(self._fieldnames)
        self._fieldnames.extend(missing)
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with self.path.open("r", encoding="utf-8", newline="") as handle:
            existing_rows = list(csv.DictReader(handle, fieldnames=old_fieldnames))
        if existing_rows:
            existing_rows = existing_rows[1:]
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
            writer.writeheader()
            for existing_row in existing_rows:
                writer.writerow(existing_row)

    def log(self, row: dict[str, Any]) -> None:
        """Append a row to the CSV file."""

        write_header = self._fieldnames is None or not self.path.exists()
        self._expand_fieldnames(row)
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)


class ExperimentLogger:
    """Combined CSV and TensorBoard logger."""

    def __init__(self, root: str | Path, backend: str = "tensorboard"):
        self.root = ensure_dir(root)
        self.backend = backend
        self.train_csv = CSVLogger(self.root / "train_log.csv")
        self.val_csv = CSVLogger(self.root / "val_log.csv")
        self.tb = SummaryWriter(log_dir=str(self.root / "tensorboard")) if backend == "tensorboard" else None

    def log_train(self, step: int, row: dict[str, Any]) -> None:
        """Log train metrics."""

        self.train_csv.log(row)
        if self.tb is not None:
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    self.tb.add_scalar(f"train/{key}", value, step)

    def log_val(self, step: int, row: dict[str, Any]) -> None:
        """Log validation metrics."""

        self.val_csv.log(row)
        if self.tb is not None:
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    self.tb.add_scalar(f"val/{key}", value, step)

    def close(self) -> None:
        """Close open logging handles."""

        if self.tb is not None:
            self.tb.close()
