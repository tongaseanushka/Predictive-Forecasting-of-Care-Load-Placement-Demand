"""Causal empirical residual intervals and coverage diagnostics."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


_NON_NEGATIVE_TARGETS = {"care_load", "discharge_demand"}


def compute_forecast_intervals(
    point: float,
    residuals: np.ndarray | pd.Series | list[float],
    target: str,
    levels: tuple[float, float] = (0.80, 0.95),
) -> dict[str, float]:
    """Compute ordered 80% and 95% prediction interval bounds from empirical residuals.

    Returns lower_95, lower_80, upper_80, upper_95 satisfying
    lower_95 <= lower_80 <= upper_80 <= upper_95.
    """
    res = np.asarray(residuals, dtype="float64")
    res = res[~np.isnan(res)]
    if len(res) == 0:
        return {
            "lower_95": float("nan"),
            "lower_80": float("nan"),
            "upper_80": float("nan"),
            "upper_95": float("nan"),
        }

    # Support configurable nominal levels while mapping to standard 80/95 artifact columns.
    low_lv, high_lv = sorted(levels)
    a_high_lo = (1.0 - high_lv) / 2.0
    a_low_lo = (1.0 - low_lv) / 2.0
    a_low_hi = 1.0 - a_low_lo
    a_high_hi = 1.0 - a_high_lo

    q_lo95, q_lo80, q_hi80, q_hi95 = np.quantile(
        res, [a_high_lo, a_low_lo, a_low_hi, a_high_hi]
    )

    l95 = float(point + q_lo95)
    l80 = float(point + q_lo80)
    u80 = float(point + q_hi80)
    u95 = float(point + q_hi95)

    if target in _NON_NEGATIVE_TARGETS:
        l95 = max(0.0, l95)
        l80 = max(0.0, l80)
        u80 = max(0.0, u80)
        u95 = max(0.0, u95)

    return {
        "lower_95": round(l95, 4),
        "lower_80": round(l80, 4),
        "upper_80": round(u80, 4),
        "upper_95": round(u95, 4),
    }


def add_causal_intervals_to_backtest(
    backtest_df: pd.DataFrame,
    min_residuals: int = 5,
    levels: tuple[float, float] = (0.80, 0.95),
    residual_source_split: str | None = None,
) -> pd.DataFrame:
    """Attach strictly causal residual prediction intervals to every backtest row.

    For a row at `origin_date`, only residuals from rows of the same `(target, horizon, model)`
    whose `target_end_date <= origin_date` are used. If `residual_source_split` is None,
    residuals come from the same `split`.
    """
    if backtest_df.empty:
        return backtest_df.copy()

    df = backtest_df.copy()
    df["_origin_ts"] = pd.to_datetime(df["origin_date"])
    df["_end_ts"] = pd.to_datetime(df["target_end_date"])

    n = len(df)
    l95_arr = np.full(n, np.nan, dtype="float64")
    l80_arr = np.full(n, np.nan, dtype="float64")
    u80_arr = np.full(n, np.nan, dtype="float64")
    u95_arr = np.full(n, np.nan, dtype="float64")
    n_res_arr = np.zeros(n, dtype="int64")

    for (split_val, target, horizon, model), grp in df.groupby(["split", "target", "horizon", "model"]):
        src_split = split_val if residual_source_split is None else residual_source_split
        pool_df = df[
            (df["split"] == src_split)
            & (df["target"] == target)
            & (df["horizon"] == horizon)
            & (df["model"] == model)
        ]
        pool_ends = pool_df["_end_ts"].to_numpy()
        pool_res = pool_df["residual"].to_numpy(dtype="float64")

        for idx, row in grp.iterrows():
            origin_np = np.datetime64(row["_origin_ts"])
            past_res = pool_res[pool_ends <= origin_np]
            past_res = past_res[~np.isnan(past_res)]
            n_res_arr[idx] = len(past_res)
            if len(past_res) < min_residuals:
                continue
            bounds = compute_forecast_intervals(
                point=float(row["y_pred"]),
                residuals=past_res,
                target=str(target),
                levels=levels,
            )
            l95_arr[idx] = bounds["lower_95"]
            l80_arr[idx] = bounds["lower_80"]
            u80_arr[idx] = bounds["upper_80"]
            u95_arr[idx] = bounds["upper_95"]

    df["n_residuals"] = n_res_arr
    df["lower_95"] = l95_arr
    df["lower_80"] = l80_arr
    df["upper_80"] = u80_arr
    df["upper_95"] = u95_arr

    valid_80 = df["lower_80"].notna() & df["upper_80"].notna()
    valid_95 = df["lower_95"].notna() & df["upper_95"].notna()
    df["covered_80"] = np.where(
        valid_80, (df["y_true"] >= df["lower_80"]) & (df["y_true"] <= df["upper_80"]), np.nan
    )
    df["covered_95"] = np.where(
        valid_95, (df["y_true"] >= df["lower_95"]) & (df["y_true"] <= df["upper_95"]), np.nan
    )

    return df.drop(columns=["_origin_ts", "_end_ts"])


def summarize_interval_coverage(
    backtest_with_intervals: pd.DataFrame,
    group_by_period: bool = False,
) -> pd.DataFrame:
    """Compute empirical 80% and 95% coverage and average interval widths."""
    if backtest_with_intervals.empty:
        return pd.DataFrame()

    valid = backtest_with_intervals.dropna(subset=["lower_80", "upper_80", "lower_95", "upper_95"]).copy()
    if valid.empty:
        return pd.DataFrame()

    group_cols: list[str] = ["split", "target", "horizon", "model"]
    if group_by_period:
        group_cols = ["split", "period", "target", "horizon", "model"]

    valid["width_80"] = valid["upper_80"] - valid["lower_80"]
    valid["width_95"] = valid["upper_95"] - valid["lower_95"]

    rows = []
    for key, grp in valid.groupby(group_cols):
        key_tuple = key if isinstance(key, tuple) else (key,)
        meta = dict(zip(group_cols, key_tuple))
        rows.append(
            {
                **meta,
                "n_intervals": int(len(grp)),
                "coverage_80_pct": round(float(grp["covered_80"].mean() * 100.0), 2),
                "coverage_95_pct": round(float(grp["covered_95"].mean() * 100.0), 2),
                "mean_width_80": round(float(grp["width_80"].mean()), 2),
                "mean_width_95": round(float(grp["width_95"].mean()), 2),
            }
        )
    return pd.DataFrame(rows).sort_values(group_cols).reset_index(drop=True)
