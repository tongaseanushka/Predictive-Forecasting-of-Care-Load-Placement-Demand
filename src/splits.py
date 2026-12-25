"""Walk-forward time-series splitting and strict overlap-free training selection."""

from __future__ import annotations

import pandas as pd


def generate_walk_forward_origins(
    aligned_df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    end_date_exclusive: str | pd.Timestamp | None,
    step_days: int,
    max_date_inclusive: str | pd.Timestamp | None = None,
) -> list[pd.Timestamp]:
    """Generate sorted forecast origin dates stepped by `step_days` calendar days."""
    if step_days <= 0:
        raise ValueError(f"step_days must be positive, got {step_days}.")

    dates = pd.to_datetime(aligned_df["date"])
    min_avail = dates.min()
    max_avail = dates.max()

    start_ts = max(pd.Timestamp(start_date), min_avail)
    upper_ts = max_avail
    if max_date_inclusive is not None:
        upper_ts = min(upper_ts, pd.Timestamp(max_date_inclusive))

    origins: list[pd.Timestamp] = []
    cur = start_ts
    while cur <= upper_ts:
        if end_date_exclusive is not None and cur >= pd.Timestamp(end_date_exclusive):
            break
        origins.append(cur)
        cur = cur + pd.Timedelta(days=step_days)
    return origins


def slice_causal_frame(aligned_df: pd.DataFrame, origin: pd.Timestamp | str) -> pd.DataFrame:
    """Return a copy of aligned_df containing strictly rows dated <= origin."""
    origin_ts = pd.Timestamp(origin)
    dates = pd.to_datetime(aligned_df["date"])
    sliced = aligned_df.loc[dates <= origin_ts].copy()
    if sliced.empty:
        raise ValueError(f"No rows exist on or before origin {origin_ts.strftime('%Y-%m-%d')}.")
    return sliced.sort_values("date").reset_index(drop=True)


def get_eligible_training_mask(
    target_df: pd.DataFrame,
    origin: pd.Timestamp | str,
    min_history_days: int = 14,
) -> pd.Series:
    """Return boolean mask of training rows whose target window ends on or before origin.

    Enforces `target_end_date <= origin` so no training target ever overlaps
    with the test period `(origin, origin + horizon]`.
    """
    origin_ts = pd.Timestamp(origin)
    first_date = pd.to_datetime(target_df["origin_date"]).min()
    min_origin = first_date + pd.Timedelta(days=min_history_days)

    return (
        target_df["is_eligible"].astype(bool)
        & (pd.to_datetime(target_df["origin_date"]) >= min_origin)
        & (pd.to_datetime(target_df["target_end_date"]) <= origin_ts)
    )
