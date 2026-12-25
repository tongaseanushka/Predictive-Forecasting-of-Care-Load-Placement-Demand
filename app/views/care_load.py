"""Care load forecast selection and capacity warning helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.kpis import classify_risk_state, compute_breach_probability


def select_forecast_rows(
    forecasts_df: pd.DataFrame,
    target: str,
    model_choice: str,
) -> pd.DataFrame:
    """Return forecast rows for `target` under either `Best` (frozen selections) or a named model."""
    sub = forecasts_df[forecasts_df["target"] == target].copy()
    if model_choice == "best":
        return sub[sub["is_selected"].astype(bool)].sort_values("horizon").reset_index(drop=True)
    return sub[sub["model"] == model_choice].sort_values("horizon").reset_index(drop=True)


def evaluate_threshold_risk(
    backtest_df: pd.DataFrame,
    point_forecast: float,
    horizon: int,
    model_name: str,
    threshold: float,
    watch_prob: float = 0.10,
    alert_prob: float = 0.30,
) -> dict[str, object]:
    """Compute empirical breach probability and risk label from causal backtest residuals."""
    res = backtest_df[
        (backtest_df["split"] == "primary_7d")
        & (backtest_df["target"] == "care_load")
        & (backtest_df["horizon"] == int(horizon))
        & (backtest_df["model"] == model_name)
    ]["residual"].to_numpy(dtype="float64")
    res = res[~np.isnan(res)]
    prob = compute_breach_probability(point_forecast, res, float(threshold))
    state_key, state_label = classify_risk_state(prob, watch_prob=watch_prob, alert_prob=alert_prob)
    return {
        "probability": prob,
        "state_key": state_key,
        "state_label": state_label,
        "n_residuals": int(len(res)),
    }


def find_first_warning_date(
    care_forecasts: pd.DataFrame,
    backtest_df: pd.DataFrame,
    threshold: float,
    alert_prob: float = 0.30,
    watch_prob: float = 0.10,
) -> dict[str, object] | None:
    """Identify the earliest forecast horizon date exceeding watch or alert probability."""
    for _, row in care_forecasts.sort_values("horizon").iterrows():
        risk = evaluate_threshold_risk(
            backtest_df=backtest_df,
            point_forecast=float(row["point"]),
            horizon=int(row["horizon"]),
            model_name=str(row["model"]),
            threshold=float(threshold),
            watch_prob=watch_prob,
            alert_prob=alert_prob,
        )
        if float(risk["probability"]) >= watch_prob:
            return {
                "target_end_date": str(row["target_end_date"]),
                "horizon": int(row["horizon"]),
                **risk,
            }
    return None
