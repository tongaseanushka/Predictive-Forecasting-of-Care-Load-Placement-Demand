"""KPI computation, capacity breach probability, surge lead time, and stability index."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_breach_probability(
    point_forecast: float,
    past_residuals: np.ndarray | pd.Series | list[float],
    threshold: float,
) -> float:
    """Compute share of `point_forecast + past_residuals` strictly exceeding `threshold`."""
    res = np.asarray(past_residuals, dtype="float64")
    res = res[~np.isnan(res)]
    if len(res) == 0:
        return 1.0 if point_forecast > threshold else 0.0
    samples = point_forecast + res
    return float(np.mean(samples > float(threshold)))


def classify_risk_state(
    probability: float,
    watch_prob: float = 0.10,
    alert_prob: float = 0.30,
) -> tuple[str, str]:
    """Map breach probability to (state_key, display_label) per design.md §7."""
    if probability >= alert_prob:
        return "high", "Act: review capacity"
    if probability >= watch_prob:
        return "watch", "Watch"
    return "low", "Low risk"


def classify_net_pressure_trend(
    net_pressure_point: float,
    neutral_band: float = 3.0,
) -> str:
    """Classify net pressure (`transfers - discharges`) as rising, steady, or falling."""
    if net_pressure_point > neutral_band:
        return "rising"
    if net_pressure_point < -neutral_band:
        return "falling"
    return "steady"


def compute_forecast_stability_index(backtest_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Forecast Stability Index = max(0, 1 - std(fold MAE) / mean(fold MAE)).

    Also reports a monthly-grouped stability index across calendar months.
    """
    if backtest_df.empty:
        return pd.DataFrame()

    df = backtest_df.copy()
    df["year_month"] = pd.to_datetime(df["origin_date"]).dt.to_period("M").astype(str)

    rows: list[dict[str, Any]] = []
    for (split, target, horizon, model), grp in df.groupby(["split", "target", "horizon", "model"]):
        fold_maes = grp["abs_error"].to_numpy(dtype="float64")
        mean_mae = float(np.mean(fold_maes))
        std_mae = float(np.std(fold_maes, ddof=1)) if len(fold_maes) >= 2 else 0.0
        fsi = max(0.0, 1.0 - std_mae / mean_mae) if mean_mae > 1e-9 else 1.0

        monthly_maes = grp.groupby("year_month")["abs_error"].mean().to_numpy(dtype="float64")
        m_mean = float(np.mean(monthly_maes))
        m_std = float(np.std(monthly_maes, ddof=1)) if len(monthly_maes) >= 2 else 0.0
        monthly_fsi = max(0.0, 1.0 - m_std / m_mean) if m_mean > 1e-9 else 1.0

        rows.append(
            {
                "split": split,
                "target": target,
                "horizon": int(horizon),
                "model": model,
                "n_folds": int(len(fold_maes)),
                "stability_index": round(fsi, 4),
                "monthly_stability_index": round(monthly_fsi, 4),
            }
        )
    return pd.DataFrame(rows).sort_values(["split", "target", "horizon", "model"]).reset_index(drop=True)


def compute_model_robustness(
    metrics_overall_pre_holdout: pd.DataFrame,
    metrics_by_period: pd.DataFrame,
    split: str = "primary_7d",
) -> pd.DataFrame:
    """Compute Model Robustness = holdout MAE / pre-holdout walk-forward MAE."""
    wf = metrics_overall_pre_holdout[metrics_overall_pre_holdout["split"] == split][
        ["target", "horizon", "model", "mae"]
    ].rename(columns={"mae": "wf_mae"})

    ho = metrics_by_period[
        (metrics_by_period["split"] == split) & (metrics_by_period["period"] == "holdout")
    ][["target", "horizon", "model", "mae", "n_scored"]].rename(
        columns={"mae": "holdout_mae", "n_scored": "holdout_n"}
    )

    merged = pd.merge(wf, ho, on=["target", "horizon", "model"], how="inner")
    merged["robustness_ratio"] = np.where(
        merged["wf_mae"] > 1e-9,
        (merged["holdout_mae"] / merged["wf_mae"]).round(4),
        np.nan,
    )
    return merged.sort_values(["target", "horizon", "model"]).reset_index(drop=True)


def compute_surge_lead_time(
    backtest_df: pd.DataFrame,
    aligned_df: pd.DataFrame,
    threshold: float,
    model: str,
    split: str = "primary_7d",
    alert_prob: float = 0.30,
    min_residuals: int = 5,
    lookback_days: int = 28,
    event_merge_days: int = 14,
) -> dict[str, Any]:
    """Backtest upward threshold crossings of `hhs_load` and measure early alert lead time.

    For each distinct upward crossing event where observed `hhs_load` moves from <= threshold
    to > threshold inside the backtest period, finds the earliest forecast origin in
    `[crossing - lookback_days, crossing)` where breach probability >= `alert_prob`.
    """
    rep = aligned_df.loc[aligned_df["is_reported"].astype(bool), ["date", "hhs_load"]].copy()
    rep["date"] = pd.to_datetime(rep["date"])
    rep = rep.sort_values("date").reset_index(drop=True)
    rep["hhs_load"] = rep["hhs_load"].astype("float64")
    rep["above"] = rep["hhs_load"] > float(threshold)
    rep["prev_above"] = rep["above"].shift(1, fill_value=False)

    sub_bt = backtest_df[
        (backtest_df["split"] == split)
        & (backtest_df["target"] == "care_load")
        & (backtest_df["model"] == model)
    ].copy()
    if sub_bt.empty:
        return {
            "threshold": float(threshold),
            "model": model,
            "event_count": 0,
            "detected_count": 0,
            "mean_lead_days": None,
            "median_lead_days": None,
            "indicative_only": True,
            "events": [],
        }

    sub_bt["origin_ts"] = pd.to_datetime(sub_bt["origin_date"])
    sub_bt["end_ts"] = pd.to_datetime(sub_bt["target_end_date"])
    min_bt_date = sub_bt["origin_ts"].min()
    max_bt_date = sub_bt["end_ts"].max()

    # Upward crossings occurring during the evaluated backtest span
    crossings = rep[
        rep["above"]
        & (~rep["prev_above"])
        & (rep["date"] >= min_bt_date)
        & (rep["date"] <= max_bt_date)
    ]["date"].tolist()

    # Merge crossings within `event_merge_days` into distinct surge episodes
    event_dates: list[pd.Timestamp] = []
    for dt in crossings:
        if not event_dates or (dt - event_dates[-1]).days > event_merge_days:
            event_dates.append(dt)

    # Precompute causal breach probabilities for every backtest row of this model
    prob_records: list[dict[str, Any]] = []
    for h, h_grp in sub_bt.groupby("horizon"):
        h_ends = h_grp["end_ts"].to_numpy()
        h_res = h_grp["residual"].to_numpy(dtype="float64")
        for _, row in h_grp.iterrows():
            o_ts = row["origin_ts"]
            past_res = h_res[h_ends <= np.datetime64(o_ts)]
            past_res = past_res[~np.isnan(past_res)]
            if len(past_res) < min_residuals:
                continue
            prob = compute_breach_probability(float(row["y_pred"]), past_res, threshold)
            prob_records.append(
                {
                    "origin_ts": o_ts,
                    "end_ts": row["end_ts"],
                    "horizon": int(h),
                    "breach_prob": prob,
                }
            )
    probs_df = pd.DataFrame(prob_records)

    events_out: list[dict[str, Any]] = []
    lead_days_list: list[int] = []

    for ev_dt in event_dates:
        earliest_alert: pd.Timestamp | None = None
        best_horizon: int | None = None
        if not probs_df.empty:
            cand = probs_df[
                (probs_df["origin_ts"] < ev_dt)
                & (probs_df["origin_ts"] >= ev_dt - pd.Timedelta(days=lookback_days))
                & (probs_df["end_ts"] >= ev_dt - pd.Timedelta(days=3))
                & (probs_df["breach_prob"] >= alert_prob)
            ].sort_values("origin_ts")
            if not cand.empty:
                earliest_alert = pd.Timestamp(cand.iloc[0]["origin_ts"])
                best_horizon = int(cand.iloc[0]["horizon"])
                lead = int((ev_dt - earliest_alert).days)
                lead_days_list.append(lead)
            else:
                lead = None
        else:
            lead = None

        events_out.append(
            {
                "crossing_date": ev_dt.strftime("%Y-%m-%d"),
                "first_alert_date": earliest_alert.strftime("%Y-%m-%d") if earliest_alert is not None else None,
                "horizon_days": best_horizon,
                "lead_days": lead,
            }
        )

    event_count = len(event_dates)
    return {
        "threshold": float(threshold),
        "model": model,
        "event_count": event_count,
        "detected_count": len(lead_days_list),
        "mean_lead_days": round(float(np.mean(lead_days_list)), 1) if lead_days_list else None,
        "median_lead_days": round(float(np.median(lead_days_list)), 1) if lead_days_list else None,
        "indicative_only": event_count < 5,
        "events": events_out,
    }
