"""Phase 0 smoke tests verifying environment dependencies, layout, and config."""

import importlib
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_required_packages_importable() -> None:
    """Verify all stack dependencies from architecture.md import cleanly."""
    for module_name in [
        "pandas",
        "numpy",
        "statsmodels",
        "sklearn",
        "plotly",
        "streamlit",
        "yaml",
        "joblib",
        "pytest",
    ]:
        importlib.import_module(module_name)


def test_project_layout_and_config() -> None:
    """Ensure core directories, config.yaml, requirements.txt, and raw CSV exist."""
    config_path = PROJECT_ROOT / "config.yaml"
    assert config_path.exists(), "Missing config.yaml at project root."
    assert (PROJECT_ROOT / "requirements.txt").exists(), "Missing requirements.txt."

    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)

    assert config["project"]["random_seed"] == 42
    raw_csv = PROJECT_ROOT / config["paths"]["raw_csv"]
    assert raw_csv.exists(), f"Missing raw CSV at {raw_csv}"

    for rel_dir in [
        "data/raw",
        "data/processed",
        "src",
        "src/models",
        "app",
        "app/views",
        "app/components",
        "artifacts",
        "notebooks",
        "reports",
        "tests",
    ]:
        assert (PROJECT_ROOT / rel_dir).is_dir(), f"Missing directory: {rel_dir}"
