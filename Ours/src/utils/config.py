"""Configuration loading and merging without a hard Hydra dependency."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from src.utils.io import load_yaml

INT_LIST_OVERRIDE_KEYS = {
    "data.patch_size",
    "evaluation.inference.roi_size",
    "model.channel_multipliers",
    "model.num_blocks_per_scale",
    "model.window_size",
}


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge dictionaries, returning a new dictionary."""

    merged = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_recursive(path: Path, visited: set[Path]) -> dict[str, Any]:
    if path in visited:
        raise ValueError(f"Cyclic config dependency detected at {path}")
    visited.add(path)
    current = load_yaml(path)
    defaults = current.pop("defaults", [])
    merged: dict[str, Any] = {}
    for item in defaults:
        include_path = (path.parent / item).resolve()
        merged = deep_merge(merged, _load_recursive(include_path, visited))
    merged = deep_merge(merged, current)
    visited.remove(path)
    return merged


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a config file and all recursively referenced defaults."""

    path = Path(config_path).resolve()
    return _load_recursive(path, visited=set())


def set_by_dotted_path(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set a nested key using dot notation."""

    keys = dotted_key.split(".")
    cursor = config
    for key in keys[:-1]:
        cursor = cursor.setdefault(key, {})
    cursor[keys[-1]] = value


def _parse_int_list_override(key: str, value: str) -> list[int]:
    if not (value.startswith("[") and value.endswith("]")):
        raise ValueError(f"Override {key} expects a list like [1,2,3], got: {value}")
    items = [item.strip() for item in value[1:-1].split(",") if item.strip()]
    if not items:
        raise ValueError(f"Override {key} expects a non-empty integer list, got: {value}")
    try:
        return [int(item) for item in items]
    except ValueError as exc:
        raise ValueError(f"Override {key} expects an integer list, got: {value}") from exc


def parse_override(raw: str) -> tuple[str, Any]:
    """Parse a KEY=VALUE command line override."""

    if "=" not in raw:
        raise ValueError(f"Override must use KEY=VALUE format, got: {raw}")
    key, value = raw.split("=", 1)
    if key in INT_LIST_OVERRIDE_KEYS:
        return key, _parse_int_list_override(key, value)
    lowered = value.lower()
    if lowered in {"true", "false"}:
        parsed: Any = lowered == "true"
    else:
        try:
            parsed = int(value)
        except ValueError:
            try:
                parsed = float(value)
            except ValueError:
                if value.startswith("[") and value.endswith("]"):
                    parsed = [item.strip() for item in value[1:-1].split(",") if item.strip()]
                else:
                    parsed = value
    return key, parsed


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply CLI overrides to a loaded configuration."""

    updated = copy.deepcopy(config)
    for raw in overrides or []:
        key, value = parse_override(raw)
        set_by_dotted_path(updated, key, value)
    return updated


def compute_config_hash(config: dict[str, Any]) -> str:
    """Return a stable short hash for an experiment configuration."""

    payload = copy.deepcopy(config)
    payload.pop("_config_hash", None)
    text = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach standard configuration arguments to a parser."""

    parser.add_argument("--config", required=True, help="Path to the experiment YAML file.")
    parser.add_argument("--set", nargs="*", default=[], help="Override config values with KEY=VALUE pairs.")
    parser.add_argument("--output-root", default=None, help="Optional override for output root directory.")
    parser.add_argument("--resume-checkpoint", default=None, help="Optional checkpoint to resume from.")
    parser.add_argument("--resume-output-dir", default=None, help="Optional existing experiment directory to continue writing into.")
    return parser


def build_timestamp() -> str:
    """Build the standard experiment timestamp string."""

    return datetime.now().strftime("%Y%m%d_%H%M%S")


def resolve_primary_reference_modality(data_cfg: dict[str, Any]) -> str:
    """Return the configured primary reference modality with backward compatibility."""

    return str(data_cfg.get("reference_primary_modality", data_cfg.get("reference_modality", "T1CE")))


def resolve_aux_reference_modalities(data_cfg: dict[str, Any]) -> list[str]:
    """Return configured auxiliary reference modalities as a normalized string list."""

    raw = data_cfg.get("aux_reference_modalities", [])
    if raw is None:
        return []
    return [str(item) for item in raw]


def resolve_phase_target_modality(config: dict[str, Any]) -> str:
    """Resolve the active target modality for the current training or preprocessing phase."""

    data_cfg = config.get("data", {})
    training_cfg = config.get("training", {})
    phase = str(training_cfg.get("phase", ""))
    reference_source = str(data_cfg.get("reference_source", "configured_reference"))
    if phase == "phase1" and reference_source == "same_target":
        if resolve_phase1_pretrain_modalities(config):
            return "MULTIMODAL"
        return str(data_cfg.get("phase1_pretrain_modality") or data_cfg.get("target_modality", "T2"))
    return str(data_cfg.get("target_modality", data_cfg.get("phase1_pretrain_modality", "T2")))


def resolve_phase1_pretrain_modalities(config: dict[str, Any]) -> list[str]:
    """Return optional phase-1 target modality candidates for random same-target restoration."""

    data_cfg = config.get("data", {})
    training_cfg = config.get("training", {})
    phase = str(training_cfg.get("phase", ""))
    if phase != "phase1":
        return []
    raw = data_cfg.get("phase1_pretrain_modalities", [])
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        return [item.strip() for item in raw.split(",") if item.strip()]
    return [str(item) for item in raw]
