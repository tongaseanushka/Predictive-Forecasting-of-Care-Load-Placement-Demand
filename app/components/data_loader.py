"""Read-only artifact loader for the Streamlit dashboard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, resolve_path


REQUIRED_ARTIFACTS = [
    "clean.csv",
    "forecasts.csv",
    "backtest.csv",
    "metrics.csv",
    "kpis.json",
    "manifest.json",
]


@dataclass(frozen=True)
class DashboardArtifacts:
    """In-memory bundle of precomputed pipeline artifacts."""

    clean: pd.DataFrame
    forecasts: pd.DataFrame
    backtest: pd.DataFrame
    metrics: pd.DataFrame
    coverage: pd.DataFrame
    kpis: dict[str, Any]
    manifest: dict[str, Any]
    quality_report: dict[str, Any]


def check_artifacts_ready(artifacts_dir: Path | str | None = None) -> tuple[bool, list[str]]:
    """Verify required precomputed artifacts exist in `artifacts/`."""
    art_dir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else resolve_path(load_config()["paths"]["artifacts_dir"])
    )
    missing = [name for name in REQUIRED_ARTIFACTS if not (art_dir / name).exists()]
    return len(missing) == 0, missing


def load_artifacts(artifacts_dir: Path | str | None = None) -> DashboardArtifacts:
    """Load all precomputed pipeline artifacts from disk without running models."""
    art_dir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else resolve_path(load_config()["paths"]["artifacts_dir"])
    )
    ready, missing = check_artifacts_ready(art_dir)
    if not ready:
        raise FileNotFoundError(
            f"Missing precomputed artifact(s) {missing} in {art_dir}. Run `python run_pipeline.py`."
        )

    clean = pd.read_csv(art_dir / "clean.csv", parse_dates=["date"])
    forecasts = pd.read_csv(art_dir / "forecasts.csv")
    backtest = pd.read_csv(art_dir / "backtest.csv")
    metrics = pd.read_csv(art_dir / "metrics.csv")

    cov_path = art_dir / "coverage.csv"
    coverage = pd.read_csv(cov_path) if cov_path.exists() else pd.DataFrame()

    kpis = json.loads((art_dir / "kpis.json").read_text(encoding="utf-8"))
    manifest = json.loads((art_dir / "manifest.json").read_text(encoding="utf-8"))

    qr_path = art_dir / "data_quality_report.json"
    quality_report = (
        json.loads(qr_path.read_text(encoding="utf-8")) if qr_path.exists() else {}
    )

    return DashboardArtifacts(
        clean=clean,
        forecasts=forecasts,
        backtest=backtest,
        metrics=metrics,
        coverage=coverage,
        kpis=kpis,
        manifest=manifest,
        quality_report=quality_report,
    )
