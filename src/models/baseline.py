"""Baseline forecasting models: Naive persistence and trailing Moving Average."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.base import Forecaster


_TARGET_SOURCE_COL = {
    "care_load": "hhs_load",
    "discharge_demand": "discharges",
    "net_pressure": "net_flow",
}


def _get_reported_series(frame: pd.DataFrame, target: str, origin: pd.Timestamp) -> pd.Series:
    """Extract non-null reported observations dated <= origin for the given target."""
    if target not in _TARGET_SOURCE_COL:
        raise ValueError(f"Unknown target '{target}'.")
    col = _TARGET_SOURCE_COL[target]
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])
    sub = df.loc[df["date"] <= origin].sort_values("date")
    reported = sub.loc[sub["is_reported"].astype(bool) & sub[col].notna(), ["date", col]].copy()
    if reported.empty:
        raise ValueError(
            f"No reported observations available on or before {origin.strftime('%Y-%m-%d')} for '{target}'."
        )
    reported[col] = reported[col].astype("float64")
    return reported.set_index("date")[col]


class NaiveForecaster(Forecaster):
    """Forecast using the latest reported value on or before the forecast origin."""

    def __init__(self) -> None:
        self.name = "naive"
        self._frame: pd.DataFrame | None = None
        self._target: str | None = None
        self._horizon: int | None = None

    def fit(self, frame: pd.DataFrame, target: str, horizon: int) -> "NaiveForecaster":
        if target not in _TARGET_SOURCE_COL:
            raise ValueError(f"Unknown target '{target}'.")
        self._frame = frame.copy()
        self._target = target
        self._horizon = horizon
        return self

    def predict(self, origin: pd.Timestamp | str) -> float:
        if self._frame is None or self._target is None:
            raise RuntimeError("NaiveForecaster must be fit before calling predict.")
        origin_ts = pd.Timestamp(origin)
        series = _get_reported_series(self._frame, self._target, origin_ts)
        return float(series.iloc[-1])


class MovingAverageForecaster(Forecaster):
    """Forecast using the trailing `window` calendar-day mean of reported values."""

    def __init__(self, window: int = 7) -> None:
        if window <= 0:
            raise ValueError(f"Moving average window must be positive, got {window}.")
        self.window = int(window)
        self.name = f"ma_{self.window}"
        self._frame: pd.DataFrame | None = None
        self._target: str | None = None
        self._horizon: int | None = None

    def fit(self, frame: pd.DataFrame, target: str, horizon: int) -> "MovingAverageForecaster":
        if target not in _TARGET_SOURCE_COL:
            raise ValueError(f"Unknown target '{target}'.")
        self._frame = frame.copy()
        self._target = target
        self._horizon = horizon
        return self

    def predict(self, origin: pd.Timestamp | str) -> float:
        if self._frame is None or self._target is None:
            raise RuntimeError("MovingAverageForecaster must be fit before calling predict.")
        origin_ts = pd.Timestamp(origin)
        series = _get_reported_series(self._frame, self._target, origin_ts)
        cutoff = origin_ts - pd.Timedelta(days=self.window - 1)
        window_vals = series.loc[series.index >= cutoff]
        if window_vals.empty:
            # Fallback to latest known value if a multi-day reporting gap spans the whole window.
            return float(series.iloc[-1])
        return float(np.mean(window_vals.to_numpy(dtype="float64")))
