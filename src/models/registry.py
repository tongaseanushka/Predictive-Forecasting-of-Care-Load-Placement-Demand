"""Model registry providing top-level picklable factory functions for parallel evaluation."""

from __future__ import annotations

from typing import Any, Callable

from src.models.base import Forecaster
from src.models.baseline import MovingAverageForecaster, NaiveForecaster
from src.models.ml import GradientBoostingForecaster, RandomForestForecaster
from src.models.statistical import ExponentialSmoothingForecaster, SARIMAForecaster


def make_naive() -> Forecaster:
    """Construct NaiveForecaster."""
    return NaiveForecaster()


def make_ma_7() -> Forecaster:
    """Construct 7-day MovingAverageForecaster."""
    return MovingAverageForecaster(window=7)


def make_ma_14() -> Forecaster:
    """Construct 14-day MovingAverageForecaster."""
    return MovingAverageForecaster(window=14)


def make_sarima() -> Forecaster:
    """Construct SARIMAForecaster."""
    return SARIMAForecaster()


def make_exp_smoothing() -> Forecaster:
    """Construct ExponentialSmoothingForecaster."""
    return ExponentialSmoothingForecaster()


def make_random_forest() -> Forecaster:
    """Construct RandomForestForecaster."""
    return RandomForestForecaster(n_jobs=1)


def make_gradient_boosting() -> Forecaster:
    """Construct GradientBoostingForecaster."""
    return GradientBoostingForecaster()


def get_model_factories(config: dict[str, Any] | None = None) -> list[Callable[[], Forecaster]]:
    """Return all configured model factories in canonical comparison order."""
    factories: list[Callable[[], Forecaster]] = [make_naive]
    if config is not None:
        for w in config["models"]["moving_average"]["windows"]:
            if int(w) == 7:
                factories.append(make_ma_7)
            elif int(w) == 14:
                factories.append(make_ma_14)
            else:
                raise ValueError(f"Unsupported moving average window {w}; add factory or use [7, 14].")
    else:
        factories.extend([make_ma_7, make_ma_14])

    factories.extend(
        [
            make_sarima,
            make_exp_smoothing,
            make_random_forest,
            make_gradient_boosting,
        ]
    )
    return factories


MODEL_DISPLAY_NAMES = {
    "naive": "Naive persistence",
    "ma_7": "Moving average (7d)",
    "ma_14": "Moving average (14d)",
    "sarima": "SARIMA",
    "exp_smoothing": "Exponential smoothing",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}
