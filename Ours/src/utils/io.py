"""I/O helpers for configuration, logs, and experiment artifacts."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import yaml


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not already exist."""

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""

    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping YAML at {path}, got {type(data)!r}")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    """Serialize a dictionary to YAML."""

    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=False)


def load_json(path: str | Path, default: Any | None = None) -> Any:
    """Load JSON content if the file exists."""

    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(data: dict[str, Any], path: str | Path, indent: int = 2) -> None:
    """Write JSON to disk."""

    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=indent)


def write_text(text: str, path: str | Path) -> None:
    """Write plain text to disk."""

    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(text)


def get_git_info(repo_root: str | Path) -> str:
    """Best-effort retrieval of git metadata for experiment logging."""

    repo_root = Path(repo_root).resolve()
    commands = [
        ["git", "-c", f"safe.directory={repo_root.as_posix()}", "rev-parse", "HEAD"],
        ["git", "-c", f"safe.directory={repo_root.as_posix()}", "status", "--short"],
    ]
    outputs: list[str] = []
    for command in commands:
        try:
            completed = subprocess.run(
                command,
                check=True,
                cwd=repo_root,
                capture_output=True,
                text=True,
            )
            outputs.append(f"$ {' '.join(command)}\n{completed.stdout.strip()}\n")
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            outputs.append(f"$ {' '.join(command)}\nUnavailable: {exc}\n")
    return "\n".join(outputs).strip()
