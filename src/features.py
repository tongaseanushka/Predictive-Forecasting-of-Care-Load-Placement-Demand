"""Causal feature engineering and target construction without data leakage."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd


def _observed_fixed_holiday(year: int, month: int, day: int) -> date:
    """Return US federal observed date for a fixed-calendar holiday."""
    dt = date(year, month, day)
    if dt.weekday() == 5:  # Saturday -> Friday
        return dt - timedelta(days=1)
    if dt.weekday() == 6:  # Sunday -> Monday
        return dt + timedelta(days=1)
    return dt


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th (1-indexed) occurrence of weekday (Mon=0..Sun=6) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of weekday (Mon=0..Sun=6) in month."""
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def get_us_federal_holidays(years: list[int]) -> set[date]:
    """Compute US federal holidays (observed) for the requested years."""
    holidays: set[date] = set()
    for yr in years:
        holidays.add(_observed_fixed_holiday(yr, 1, 1))       # New Year's Day
        holidays.add(_nth_weekday_of_month(yr, 1, 0, 3))      # MLK Jr. Day
        holidays.add(_nth_weekday_of_month(yr, 2, 0, 3))      # Presidents' Day
        holidays.add(_last_weekday_of_month(yr, 5, 0))        # Memorial Day
        if yr >= 2021:
            holidays.add(_observed_fixed_holiday(yr, 6, 19))  # Juneteenth
        holidays.add(_observed_fixed_holiday(yr, 7, 4))       # Independence Day
        holidays.add(_nth_weekday_of_month(yr, 9, 0, 1))      # Labor Day
        holidays.add(_nth_weekday_of_month(yr, 10, 0, 2))     # Columbus Day
        holidays.add(_observed_fixed_holiday(yr, 11, 11))   # Veterans Day
        holidays.add(_nth_weekday_of_month(yr, 11, 3, 4))     # Thanksgiving Day
        holidays.add(_observed_fixed_holiday(yr, 12, 25))   # Christmas Day
    return holidays


def is_us_federal_holiday(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Return integer 0/1 flags indicating US federal holidays for each timestamp."""
    dt_index = pd.DatetimeIndex(dates)
    years = sorted({int(y) for y in dt_index.year.unique()} | {int(dt_index.min().year) - 1, int(dt_index.max().year) + 1})
    holiday_set = get_us_federal_holidays(years)
    return np.array([1 if d.date() in holiday_set else 0 for d in dt_index], dtype=np.int64)


def build_feature_matrix(
    aligned_df: pd.DataFrame,
    horizon: int,
    lag_days: list[int] | None = None,
    rolling_windows: list[int] | None = None,
    gap_window_days: int = 7,
) -> pd.DataFrame:
    """Build strictly causal origin-time features for a given forecast horizon.

    Every feature at origin row `t` depends exclusively on rows dated `<= t`
    and deterministic calendar attributes of `t` and `t + horizon`.
    Trailing rolling statistics use only reported values without centering or backfill.
    """
    if horizon <= 0:
        raise ValueError(f"Horizon must be positive, got {horizon}.")

    lags = lag_days if lag_days is not None else [0, 1, 7, 14]
    windows = rolling_windows if rolling_windows is not None else [7, 14]

    df = aligned_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Ensure strictly monotonic daily calendar grid so .shift(k) equals k calendar days.
    diffs = df["date"].diff().dropna().dt.days
    if not (diffs == 1).all():
        raise ValueError("Aligned dataframe must have a contiguous 1-day calendar index before feature extraction.")

    feats = pd.DataFrame({"date": df["date"]})

    # 1. Causal stock lags and momentum deltas
    for col in ["hhs_load_ffill", "cbp_load_ffill"]:
        s = df[col].astype("float64")
        for lag in lags:
            feats[f"{col}_lag{lag}"] = s.shift(lag)
    feats["hhs_diff_1"] = feats["hhs_load_ffill_lag0"] - feats["hhs_load_ffill_lag1"]
    feats["hhs_diff_7"] = feats["hhs_load_ffill_lag0"] - feats["hhs_load_ffill_lag7"]
    feats["hhs_diff_14"] = feats["hhs_load_ffill_lag0"] - feats["hhs_load_ffill_lag14"]

    # 2. Causal flow lags (unreported days remain NaN)
    for col in ["net_flow", "transfers", "discharges", "cbp_intake"]:
        s = df[col].astype("float64")
        for lag in lags:
            feats[f"{col}_lag{lag}"] = s.shift(lag)

    # 3. Trailing rolling mean and variance over reported values only
    for col in ["hhs_load", "cbp_load", "transfers", "discharges", "cbp_intake", "net_flow"]:
        s = df[col].astype("float64")
        for w in windows:
            feats[f"{col}_roll{w}_mean"] = s.rolling(window=w, min_periods=1).mean()
            feats[f"{col}_roll{w}_var"] = s.rolling(window=w, min_periods=2).var(ddof=1)

    # 4. Gap features
    feats["days_since_report"] = df["days_since_report"].astype("int64")
    feats["reports_last_7d"] = (
        df["is_reported"].astype("int64").rolling(window=gap_window_days, min_periods=1).sum()
    )

    # 5. Deterministic calendar features at origin t and target date t + horizon
    feats["origin_dow"] = df["date"].dt.dayofweek.astype("int64")
    feats["origin_month"] = df["date"].dt.month.astype("int64")
    feats["origin_is_holiday"] = is_us_federal_holiday(df["date"])

    target_dates = df["date"] + pd.to_timedelta(horizon, unit="D")
    feats["target_dow"] = target_dates.dt.dayofweek.astype("int64")
    feats["target_month"] = target_dates.dt.month.astype("int64")
    feats["target_is_holiday"] = is_us_federal_holiday(target_dates)

    return feats


def build_target_frame(
    aligned_df: pd.DataFrame,
    target: str,
    horizon: int,
) -> pd.DataFrame:
    """Build target values and strict eligibility flags for a given target and horizon.

    Targets:
    - care_load: observed `hhs_load` at t + h; eligible only when t + h is reported.
    - discharge_demand: mean reported `discharges` in (t, t + h]; eligible when >= 1 day
      in (t, t + h] is reported and t + h falls within the dataset date range.
    - net_pressure: mean reported `transfers - discharges` in (t, t + h]; same eligibility.
    """
    if horizon <= 0:
        raise ValueError(f"Horizon must be positive, got {horizon}.")

    df = aligned_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    n = len(df)
    dates = df["date"]
    target_end_dates = dates + pd.to_timedelta(horizon, unit="D")
    max_date = dates.iloc[-1]
    in_bounds = target_end_dates <= max_date

    anchor_hhs = df["hhs_load_ffill"].astype("float64")
    is_rep = df["is_reported"].astype(bool).to_numpy()

    if target == "care_load":
        y_vals = df["hhs_load"].astype("float64").shift(-horizon)
        target_rep = df["is_reported"].shift(-horizon, fill_value=False).astype(bool)
        is_eligible = in_bounds & target_rep & y_vals.notna()
        y_delta = y_vals - anchor_hhs
    elif target in {"discharge_demand", "net_pressure"}:
        src_col = "discharges" if target == "discharge_demand" else "net_flow"
        raw_vals = df[src_col].astype("float64").to_numpy()
        y_arr = np.full(n, np.nan, dtype="float64")
        rep_cnt = np.zeros(n, dtype="int64")
        for i in range(n):
            end_idx = i + horizon
            if end_idx >= n:
                continue
            window_vals = raw_vals[i + 1 : end_idx + 1]
            window_rep = is_rep[i + 1 : end_idx + 1]
            valid = window_vals[window_rep & ~np.isnan(window_vals)]
            rep_cnt[i] = len(valid)
            if len(valid) > 0:
                y_arr[i] = float(np.mean(valid))
        y_vals = pd.Series(y_arr, index=df.index)
        is_eligible = in_bounds & (pd.Series(rep_cnt, index=df.index) > 0) & y_vals.notna()
        y_delta = y_vals  # Window targets are forecasted directly on flow scale
    else:
        raise ValueError(
            f"Unknown target '{target}'. Expected one of: 'care_load', 'discharge_demand', 'net_pressure'."
        )

    return pd.DataFrame(
        {
            "origin_date": dates,
            "target_end_date": target_end_dates,
            "y": y_vals,
            "anchor_hhs_load": anchor_hhs,
            "y_delta": y_delta,
            "is_eligible": is_eligible.astype(bool),
        }
    )
