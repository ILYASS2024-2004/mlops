"""Centralized configuration loader backed by params.yaml and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(os.getenv("HOUSING_CONFIG_PATH", "params.yaml"))


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from disk.

    Args:
        config_path: Optional override path to params.yaml.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path.resolve()}")

    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML configuration in {path}")
    return config


def resolve_path(relative_or_abs: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a path relative to project root (or custom base_dir)."""
    path = Path(relative_or_abs)
    if path.is_absolute():
        return path
    root = Path(base_dir) if base_dir is not None else Path.cwd()
    return root / path
