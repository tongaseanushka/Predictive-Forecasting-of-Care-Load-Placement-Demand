"""Statistical forecasting models: SARIMA (SARIMAX with missing values) and Exponential Smoothing."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import load_config
from src.models.base import Forecaster


_TARGET_COL = {
    "care_load": "hhs_load",
    "discharge_demand": "discharges",
    "net_pressure": "net_flow",
}

_NON_NEGATIVE_TARGETS = {"care_load", "discharge_demand"}


def _expected_reporting_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    """Return mask of typical reporting days (Sunday=6, Monday=0 .. Thursday=3)."""
    return dates.dayofweek.isin([6, 0, 1, 2, 3])


class SARIMAForecaster(Forecaster):
    """Daily SARIMAX forecaster that handles unreported NaN days natively.

    Selects (order, seasonal_order) on training data by AIC over the configured grid.
    To keep walk-forward backtests tractable while remaining strictly causal, order selection
    is refreshed every `reselect_every_days` calendar days using only data dated <= origin.
    """

    def __init__(
        self,
        order_grid: list[tuple[int, int, int]] | None = None,
        seasonal_order_grid: list[tuple[int, int, int, int]] | None = None,
        reselect_every_days: int | None = None,
        maxiter: int | None = None,
    ) -> None:
        cfg = load_config()["models"]["sarima"]
        self.order_grid = [tuple(o) for o in (order_grid or cfg["order_grid"])]
        self.seasonal_order_grid = [tuple(s) for s in (seasonal_order_grid or cfg["seasonal_order_grid"])]
        self.reselect_every_days = int(
            cfg.get("reselect_every_days", 28) if reselect_every_days is None else reselect_every_days
        )
        self.maxiter = int(cfg.get("maxiter", 40) if maxiter is None else maxiter)
        self.name = "sarima"

        # Strictly causal caches keyed by (target, origin_ts)
        self._order_history: dict[str, list[tuple[pd.Timestamp, tuple[int, int, int], tuple[int, int, int, int]]]] = {}
        self._forecast_cache: dict[tuple[str, pd.Timestamp, int], np.ndarray] = {}
        self._selected_orders_log: list[dict[str, Any]] = []
        self._active_target: str | None = None
        self._active_horizon: int | None = None
        self._active_frame: pd.DataFrame | None = None

    def _select_order_causal(
        self,
        series: pd.Series,
        target: str,
        origin_ts: pd.Timestamp,
    ) -> tuple[tuple[int, int, int], tuple[int, int, int, int]]:
        """Return an AIC-selected (order, seasonal_order) using only data <= origin_ts."""
        history = self._order_history.get(target, [])
        for sel_date, ord_, seas in reversed(history):
            if sel_date <= origin_ts and (origin_ts - sel_date).days < self.reselect_every_days:
                return ord_, seas

        best_aic = np.inf
        best_spec: tuple[tuple[int, int, int], tuple[int, int, int, int]] | None = None
        errors: list[str] = []

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for ord_ in self.order_grid:
                for seas in self.seasonal_order_grid:
                    try:
                        mod = SARIMAX(
                            series,
                            order=ord_,
                            seasonal_order=seas,
                            enforce_stationarity=True,
                            enforce_invertibility=True,
                        )
                        res = mod.fit(disp=False, maxiter=self.maxiter)
                        if np.isfinite(res.aic) and res.aic < best_aic:
                            best_aic = float(res.aic)
                            best_spec = (ord_, seas)
                    except (ValueError, np.linalg.LinAlgError, RuntimeError) as exc:
                        errors.append(f"{ord_}/{seas}: {exc}")

        if best_spec is None:
            # Deterministic safe fallback if all constrained candidates fail to converge on an early fold.
            best_spec = ((1, 1, 0), (0, 0, 0, 0))
            best_aic = float("nan")

        self._order_history.setdefault(target, []).append((origin_ts, best_spec[0], best_spec[1]))
        self._selected_orders_log.append(
            {
                "target": target,
                "origin_date": origin_ts.strftime("%Y-%m-%d"),
                "order": list(best_spec[0]),
                "seasonal_order": list(best_spec[1]),
                "aic": round(best_aic, 2),
            }
        )
        return best_spec

    def fit(self, frame: pd.DataFrame, target: str, horizon: int) -> "SARIMAForecaster":
        if target not in _TARGET_COL:
            raise ValueError(f"Unknown target '{target}'.")
        if horizon <= 0:
            raise ValueError(f"Horizon must be positive, got {horizon}.")
        self._active_target = target
        self._active_horizon = int(horizon)
        self._active_frame = frame
        return self

    def predict(self, origin: pd.Timestamp | str) -> float:
        if self._active_frame is None or self._active_target is None or self._active_horizon is None:
            raise RuntimeError("SARIMAForecaster must be fit before calling predict.")

        origin_ts = pd.Timestamp(origin)
        target = self._active_target
        horizon = self._active_horizon
        col = _TARGET_COL[target]

        df = self._active_frame
        dates = pd.to_datetime(df["date"])
        df = df.loc[dates <= origin_ts].sort_values("date")
        if df.empty:
            raise ValueError(f"No causal data available up to {origin_ts.strftime('%Y-%m-%d')}.")

        cache_key = (target, origin_ts, int(len(df)))
        if cache_key in self._forecast_cache and len(self._forecast_cache[cache_key]) >= horizon:
            preds = self._forecast_cache[cache_key][:horizon]
        else:
            series = df.assign(date=pd.to_datetime(df["date"])).set_index("date")[col].astype("float64")
            series = series.asfreq("D")
            if series.dropna().shape[0] < 14:
                raise ValueError(
                    f"SARIMAForecaster needs at least 14 reported observations up to {origin_ts.date()}."
                )

            ord_, seas = self._select_order_causal(series, target=target, origin_ts=origin_ts)
            steps = max(horizon, 28)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    mod = SARIMAX(
                        series,
                        order=ord_,
                        seasonal_order=seas,
                        enforce_stationarity=True,
                        enforce_invertibility=True,
                    )
                    res = mod.fit(disp=False, maxiter=self.maxiter)
                    fc = res.get_forecast(steps=steps).predicted_mean.to_numpy(dtype="float64")
                except (ValueError, np.linalg.LinAlgError, RuntimeError):
                    mod = SARIMAX(
                        series,
                        order=(1, 1, 0),
                        seasonal_order=(0, 0, 0, 0),
                        enforce_stationarity=True,
                        enforce_invertibility=True,
                    )
                    res = mod.fit(disp=False, maxiter=self.maxiter)
                    fc = res.get_forecast(steps=steps).predicted_mean.to_numpy(dtype="float64")

            if not np.all(np.isfinite(fc)):
                raise RuntimeError(
                    f"SARIMAX produced non-finite forecast for target '{target}' at {origin_ts.date()}."
                )
            self._forecast_cache[cache_key] = fc
            preds = fc[:horizon]

        if target == "care_load":
            val = float(preds[horizon - 1])
        else:
            future_dates = pd.date_range(origin_ts + pd.Timedelta(days=1), periods=horizon, freq="D")
            rep_mask = _expected_reporting_mask(future_dates)
            selected = preds[rep_mask] if np.any(rep_mask) else preds
            val = float(np.mean(selected))

        if target in _NON_NEGATIVE_TARGETS:
            val = max(0.0, val)
        return val


class ExponentialSmoothingForecaster(Forecaster):
    """Damped-trend additive Exponential Smoothing forecaster.

    - For stock target `care_load`, uses the causally forward-filled daily `hhs_load_ffill` series.
    - For flow targets (`discharge_demand`, `net_pressure`), fits directly on observed reported
      flow rows without forward-filling unreported days, and averages over expected reporting days.
    """

    def __init__(
        self,
        trend: str | None = None,
        damped_trend: bool | None = None,
        seasonal: str | None = None,
    ) -> None:
        cfg = load_config()["models"]["exponential_smoothing"]
        self.trend = cfg["trend"] if trend is None else trend
        self.damped_trend = bool(cfg["damped_trend"] if damped_trend is None else damped_trend)
        self.seasonal = cfg["seasonal"] if seasonal is None else seasonal
        self.name = "exp_smoothing"

        self._frame: pd.DataFrame | None = None
        self._target: str | None = None
        self._horizon: int | None = None

    def fit(self, frame: pd.DataFrame, target: str, horizon: int) -> "ExponentialSmoothingForecaster":
        if target not in _TARGET_COL:
            raise ValueError(f"Unknown target '{target}'.")
        if horizon <= 0:
            raise ValueError(f"Horizon must be positive, got {horizon}.")
        self._frame = frame
        self._target = target
        self._horizon = int(horizon)
        return self

    def predict(self, origin: pd.Timestamp | str) -> float:
        if self._frame is None or self._target is None or self._horizon is None:
            raise RuntimeError("ExponentialSmoothingForecaster must be fit before calling predict.")

        origin_ts = pd.Timestamp(origin)
        target = self._target
        horizon = self._horizon

        df = self._frame
        dates = pd.to_datetime(df["date"])
        df = df.loc[dates <= origin_ts].sort_values("date")
        if df.empty:
            raise ValueError(f"No causal data available up to {origin_ts.strftime('%Y-%m-%d')}.")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if target == "care_load":
                series = df.assign(date=pd.to_datetime(df["date"])).set_index("date")["hhs_load_ffill"].astype("float64").asfreq("D")
                if series.dropna().shape[0] < 10:
                    raise ValueError(
                        f"ExponentialSmoothing needs >= 10 observations for '{target}' up to {origin_ts.date()}."
                    )
                model = ExponentialSmoothing(
                    series.to_numpy(),
                    trend=self.trend,
                    damped_trend=self.damped_trend,
                    seasonal=self.seasonal,
                    initialization_method="estimated",
                )
                fit_res = model.fit(optimized=True)
                fc = fit_res.forecast(horizon)
                val = float(fc[-1])
            else:
                col = _TARGET_COL[target]
                rep = df.loc[df["is_reported"].astype(bool) & df[col].notna(), col].astype("float64")
                if len(rep) < 10:
                    raise ValueError(
                        f"ExponentialSmoothing needs >= 10 reported values for '{target}' up to {origin_ts.date()}."
                    )
                future_dates = pd.date_range(origin_ts + pd.Timedelta(days=1), periods=horizon, freq="D")
                n_rep_steps = max(1, int(np.sum(_expected_reporting_mask(future_dates))))
                model = ExponentialSmoothing(
                    rep.to_numpy(),
                    trend=self.trend,
                    damped_trend=self.damped_trend,
                    seasonal=self.seasonal,
                    initialization_method="estimated",
                )
                fit_res = model.fit(optimized=True)
                fc = fit_res.forecast(n_rep_steps)
                val = float(np.mean(fc))

        if not np.isfinite(val):
            raise RuntimeError(
                f"ExponentialSmoothing produced non-finite forecast for '{target}' at {origin_ts.date()}."
            )
        if target in _NON_NEGATIVE_TARGETS:
            val = max(0.0, val)
        return val
