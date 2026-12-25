"""What-if flow scenario overlay (`baseline + cumulative change in net flows`)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def count_expected_reporting_days(
    origin_date: pd.Timestamp | str,
    horizon: int,
) -> int:
    """Count expected reporting days (Sunday–Thursday) in `(origin_date, origin_date + horizon]`."""
    if horizon <= 0:
        raise ValueError(f"Horizon must be positive, got {horizon}.")
    origin_ts = pd.Timestamp(origin_date)
    future_dates = pd.date_range(origin_ts + pd.Timedelta(days=1), periods=int(horizon), freq="D")
    # Program reports Sunday (6), Monday (0), Tuesday (1), Wednesday (2), Thursday (3).
    return int(future_dates.dayofweek.isin([6, 0, 1, 2, 3]).sum())


def get_recent_baseline_flows(
    aligned_df: pd.DataFrame,
    origin_date: pd.Timestamp | str | None = None,
    lookback_days: int = 14,
) -> dict[str, float]:
    """Compute recent reported average daily transfers and discharges up to `origin_date`."""
    df = aligned_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    if origin_date is not None:
        df = df[df["date"] <= pd.Timestamp(origin_date)]
    rep = df[df["is_reported"].astype(bool)].sort_values("date")
    if rep.empty:
        raise ValueError("No reported rows available to compute baseline flow rates.")

    end_ts = rep["date"].max()
    window = rep[rep["date"] > end_ts - pd.Timedelta(days=lookback_days)]
    if window.empty:
        window = rep.tail(1)

    return {
        "mean_transfers": float(window["transfers"].astype("float64").mean()),
        "mean_discharges": float(window["discharges"].astype("float64").mean()),
    }


def apply_flow_scenario(
    forecasts_df: pd.DataFrame,
    baseline_transfers: float,
    baseline_discharges: float,
    transfers_pct: float = 0.0,
    discharges_pct: float = 0.0,
) -> pd.DataFrame:
    """Apply percentage adjustments to transfers and discharges onto precomputed forecasts.

    Per architecture.md §9:
    - `care_load`: `baseline + cumulative change in (transfers - discharges)` over expected reporting days.
    - `discharge_demand`: `baseline * (1 + discharges_pct / 100)` (or additive delta on discharge rate).
    - `net_pressure`: `baseline + delta_transfers - delta_discharges`.

    Zero-change (`transfers_pct=0, discharges_pct=0`) returns the exact baseline values.
    """
    out = forecasts_df.copy()
    delta_transfers = float(baseline_transfers) * (float(transfers_pct) / 100.0)
    delta_discharges = float(baseline_discharges) * (float(discharges_pct) / 100.0)
    delta_net = delta_transfers - delta_discharges

    scen_points = np.zeros(len(out), dtype="float64")
    scen_l95 = np.zeros(len(out), dtype="float64")
    scen_l80 = np.zeros(len(out), dtype="float64")
    scen_u80 = np.zeros(len(out), dtype="float64")
    scen_u95 = np.zeros(len(out), dtype="float64")

    for i, (_, row) in enumerate(out.iterrows()):
        target = str(row["target"])
        horizon = int(row["horizon"])
        base_pt = float(row["point"])

        if target == "care_load":
            n_rep = count_expected_reporting_days(row["origin_date"], horizon)
            shift = delta_net * n_rep
            scen_points[i] = max(0.0, base_pt + shift)
            scen_l95[i] = max(0.0, float(row["lower_95"]) + shift)
            scen_l80[i] = max(0.0, float(row["lower_80"]) + shift)
            scen_u80[i] = max(0.0, float(row["upper_80"]) + shift)
            scen_u95[i] = max(0.0, float(row["upper_95"]) + shift)
        elif target == "discharge_demand":
            scale = 1.0 + float(discharges_pct) / 100.0
            shift = base_pt * (scale - 1.0)
            scen_points[i] = max(0.0, base_pt + shift)
            scen_l95[i] = max(0.0, float(row["lower_95"]) + shift)
            scen_l80[i] = max(0.0, float(row["lower_80"]) + shift)
            scen_u80[i] = max(0.0, float(row["upper_80"]) + shift)
            scen_u95[i] = max(0.0, float(row["upper_95"]) + shift)
        elif target == "net_pressure":
            shift = delta_net
            scen_points[i] = base_pt + shift
            scen_l95[i] = float(row["lower_95"]) + shift
            scen_l80[i] = float(row["lower_80"]) + shift
            scen_u80[i] = float(row["upper_80"]) + shift
            scen_u95[i] = float(row["upper_95"]) + shift
        else:
            raise ValueError(f"Unknown target '{target}' in scenario calculation.")

    out["scenario_point"] = np.round(scen_points, 4)
    out["scenario_lower_95"] = np.round(scen_l95, 4)
    out["scenario_lower_80"] = np.round(scen_l80, 4)
    out["scenario_upper_80"] = np.round(scen_u80, 4)
    out["scenario_upper_95"] = np.round(scen_u95, 4)
    return out
