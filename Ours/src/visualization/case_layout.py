"""Canonical per-case artifact layout helpers."""

from __future__ import annotations

from pathlib import Path

from src.utils.io import ensure_dir


def prepare_case_layout(case_dir: str | Path) -> dict[str, Path]:
    """Create and return the canonical directory layout for one case."""

    root = ensure_dir(Path(case_dir))
    layout = {
        "root": root,
        "volumes": ensure_dir(root / "volumes"),
        "views": ensure_dir(root / "views"),
        "gate": ensure_dir(root / "gate"),
        "debug": ensure_dir(root / "debug"),
        "debug_views": ensure_dir(root / "debug" / "views"),
        "debug_gate": ensure_dir(root / "debug" / "gate"),
    }
    return layout


def volume_output_path(case_dir: str | Path, stem: str) -> Path:
    """Return the canonical NIfTI path for a saved case volume."""

    return prepare_case_layout(case_dir)["volumes"] / f"{stem}.nii.gz"


def view_output_path(case_dir: str | Path, stem: str, debug: bool = False) -> Path:
    """Return the canonical PNG path for a saved case view."""

    key = "debug_views" if debug else "views"
    return prepare_case_layout(case_dir)[key] / f"{stem}.png"


def resolve_case_volume_path(case_dir: str | Path, stem: str) -> Path | None:
    """Find a core volume path across clean and legacy layouts."""

    case_dir = Path(case_dir)
    candidates = [
        case_dir / "volumes" / f"{stem}.nii.gz",
        case_dir / f"{stem}.nii.gz",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None
