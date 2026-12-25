"""Tests for Phase 5 prediction intervals, KPIs, surge lead time, and scenarios."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ingest import align_calendar
from src.intervals import (
    add_causal_intervals_to_backtest,
    compute_forecast_intervals,
    summarize_interval_coverage,
)
from src.kpis import (
    classify_net_pressure_trend,
    classify_risk_state,
    compute_breach_probability,
    compute_forecast_stability_index,
    compute_surge_lead_time,
)
from src.scenarios import apply_flow_scenario, count_expected_reporting_days


def test_interval_bounds_ordered_and_causal() -> None:
    """Interval bounds satisfy lower_95 <= lower_80 <= upper_80 <= upper_95 and use only past residuals."""
    rng = np.random.default_rng(42)
    res = rng.normal(loc=0.0, scale=50.0, size=60)
    bounds = compute_forecast_intervals(point=2400.0, residuals=res, target="care_load")
    assert bounds["lower_95"] <= bounds["lower_80"] <= bounds["upper_80"] <= bounds["upper_95"]
    assert bounds["lower_95"] >= 0.0

    # Verify causal backtest interval attachment ignores future residuals
    bt = pd.DataFrame(
        [
            {
                "split": "primary_7d",
                "period": "2024_wf",
                "origin_date": f"2024-01-{1 + 7 * i:02d}",
                "target_end_date": f"2024-01-{8 + 7 * i:02d}",
                "target": "care_load",
                "horizon": 7,
                "model": "naive",
                "y_true": 2000.0 + 10 * i,
                "y_pred": 2000.0,
                "residual": 10.0 * i,
                "abs_error": 10.0 * i,
            }
            for i in range(4)
        ]
    )
    # Add a huge future residual at the end
    bt.loc[3, "residual"] = 100000.0
    out = add_causal_intervals_to_backtest(bt, min_residuals=2)
    # Row 0 and row 1 only have 0 or 1 past residual -> NaN
    assert pd.isna(out.loc[0, "lower_80"])
    assert pd.isna(out.loc[1, "lower_80"])
    # Row 2 (origin Jan 15) sees rows 0 (end Jan 8) and 1 (end Jan 15), NOT row 3!
    assert out.loc[2, "n_residuals"] == 2
    assert out.loc[2, "upper_95"] < 2100.0

    cov = summarize_interval_coverage(out)
    assert len(cov) == 1
    assert cov.loc[0, "n_intervals"] == 2


def test_breach_probability_risk_states_stability_and_lead_time() -> None:
    """Verify KPI definitions, risk mapping, and surge lead time event detection."""
    prob = compute_breach_probability(2500.0, [-100.0, -50.0, 20.0, 60.0], threshold=2510.0)
    # 2500 + residuals = [2400, 2450, 2520, 2560] -> 2/4 = 0.5 above 2510
    assert prob == pytest.approx(0.5)

    assert classify_risk_state(0.05) == ("low", "Low risk")
    assert classify_risk_state(0.15) == ("watch", "Watch")
    assert classify_risk_state(0.30) == ("high", "Act: review capacity")

    assert classify_net_pressure_trend(10.0) == "rising"
    assert classify_net_pressure_trend(-10.0) == "falling"
    assert classify_net_pressure_trend(1.0) == "steady"

    bt_stab = pd.DataFrame(
        [
            {"split": "primary_7d", "origin_date": "2024-01-01", "target": "care_load", "horizon": 7, "model": "m", "abs_error": 10.0},
            {"split": "primary_7d", "origin_date": "2024-02-01", "target": "care_load", "horizon": 7, "model": "m", "abs_error": 10.0},
        ]
    )
    fsi = compute_forecast_stability_index(bt_stab)
    assert fsi.loc[0, "stability_index"] == pytest.approx(1.0)

    # Surge lead time test with a synthetic crossing on 2024-02-01
    dates = pd.date_range("2024-01-01", "2024-02-15", freq="D")
    rep_rows = []
    for d in dates:
        if d.dayofweek in (4, 5):
            continue
        load = 2200 if d < pd.Timestamp("2024-02-01") else 2600
        rep_rows.append(
            {
                "date": d,
                "cbp_intake": 10,
                "cbp_load": 50,
                "transfers": 10,
                "hhs_load": load,
                "discharges": 10,
                "flag_transfers_gt_cbp_load": False,
            }
        )
    aligned = align_calendar(pd.DataFrame(rep_rows))

    # Build synthetic backtest rows with calm h=14 residuals then high forecast on Jan 22 predicting 2600 on Feb 5
    bt_rows = []
    for o in ["2024-01-01", "2024-01-08"]:
        o_ts = pd.Timestamp(o)
        e_ts = o_ts + pd.Timedelta(days=14)
        bt_rows.append(
            {
                "split": "primary_7d",
                "origin_date": o,
                "target_end_date": e_ts.strftime("%Y-%m-%d"),
                "target": "care_load",
                "horizon": 14,
                "model": "m",
                "y_true": 2200.0,
                "y_pred": 2200.0,
                "residual": 0.0,
            }
        )
    bt_rows.append(
        {
            "split": "primary_7d",
            "origin_date": "2024-01-22",
            "target_end_date": "2024-02-05",
            "target": "care_load",
            "horizon": 14,
            "model": "m",
            "y_true": 2600.0,
            "y_pred": 2580.0,
            "residual": 20.0,
        }
    )
    slt = compute_surge_lead_time(
        backtest_df=pd.DataFrame(bt_rows),
        aligned_df=aligned,
        threshold=2500.0,
        model="m",
        min_residuals=1,
    )
    assert slt["event_count"] == 1
    assert slt["detected_count"] == 1
    assert slt["mean_lead_days"] == 10.0  # Feb 1 - Jan 22


def test_zero_change_scenario_equals_baseline() -> None:
    """Required test: zero-change scenario must return exact baseline forecasts."""
    fc = pd.DataFrame(
        [
            {
                "origin_date": "2025-12-21",
                "target": "care_load",
                "model": "sarima",
                "horizon": 14,
                "point": 2500.0,
                "lower_95": 2200.0,
                "lower_80": 2300.0,
                "upper_80": 2700.0,
                "upper_95": 2800.0,
            },
            {
                "origin_date": "2025-12-21",
                "target": "discharge_demand",
                "model": "sarima",
                "horizon": 7,
                "point": 12.0,
                "lower_95": 4.0,
                "lower_80": 6.0,
                "upper_80": 18.0,
                "upper_95": 22.0,
            },
            {
                "origin_date": "2025-12-21",
                "target": "net_pressure",
                "model": "sarima",
                "horizon": 7,
                "point": -2.5,
                "lower_95": -20.0,
                "lower_80": -12.0,
                "upper_80": 8.0,
                "upper_95": 15.0,
            },
        ]
    )
    zero_df = apply_flow_scenario(fc, baseline_transfers=10.0, baseline_discharges=12.0, transfers_pct=0.0, discharges_pct=0.0)
    assert np.allclose(zero_df["scenario_point"], zero_df["point"])
    assert np.allclose(zero_df["scenario_lower_95"], zero_df["lower_95"])
    assert np.allclose(zero_df["scenario_lower_80"], zero_df["lower_80"])
    assert np.allclose(zero_df["scenario_upper_80"], zero_df["upper_80"])
    assert np.allclose(zero_df["scenario_upper_95"], zero_df["upper_95"])

    # +50% transfers increases care_load by 0.5 * 10 * n_rep_days
    # Origin Dec 21 2025 is Sunday; next 14 days have 10 Sun-Thu reporting days
    assert count_expected_reporting_days("2025-12-21", 14) == 10
    up_df = apply_flow_scenario(fc, baseline_transfers=10.0, baseline_discharges=12.0, transfers_pct=50.0, discharges_pct=0.0)
    assert up_df.loc[0, "scenario_point"] == pytest.approx(2500.0 + 5.0 * 10)
