"""Configuration loading and path resolution helpers."""

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load project settings from YAML and resolve project root."""
    path = Path(config_path) if config_path is not None else PROJECT_ROOT / "config.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"Configuration file not found at {path}. Ensure config.yaml exists at the repository root."
        )
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration in {path} must be a YAML mapping.")
    return config


def resolve_path(relative_or_abs: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a configured path relative to the project root (or given base_dir)."""
    p = Path(relative_or_abs)
    if p.is_absolute():
        return p
    root = base_dir if base_dir is not None else PROJECT_ROOT
    return root / p
