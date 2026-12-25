"""Tests for Phase 3 causal features, walk-forward splits, evaluation metrics, and baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    assign_period_label,
    compute_metrics,
    run_walk_forward_backtest,
    summarize_backtest_metrics,
)
from src.features import build_feature_matrix, build_target_frame
from src.ingest import align_calendar
from src.models.baseline import MovingAverageForecaster, NaiveForecaster
from src.splits import generate_walk_forward_origins, get_eligible_training_mask, slice_causal_frame


def _make_sample_aligned() -> pd.DataFrame:
    """Create a synthetic 45-day reported dataset with Friday/Saturday gaps."""
    dates = pd.date_range("2024-01-01", periods=45, freq="D")
    rows = []
    for idx, d in enumerate(dates):
        if d.dayofweek in (4, 5):  # skip Friday, Saturday
            continue
        rows.append(
            {
                "date": d,
                "cbp_intake": 10 + (idx % 5),
                "cbp_load": 50 + idx,
                "transfers": 15 + (idx % 3),
                "hhs_load": 1000 + 10 * idx,
                "discharges": 10 + (idx % 4),
                "flag_transfers_gt_cbp_load": False,
            }
        )
    return align_calendar(pd.DataFrame(rows))


def test_no_future_leakage_in_features() -> None:
    """Mutating observations strictly after origin must not change features at origin."""
    aligned = _make_sample_aligned()
    origin_date = pd.Timestamp("2024-02-01")

    feats_before = build_feature_matrix(aligned, horizon=7)
    row_before = feats_before.loc[feats_before["date"] == origin_date].reset_index(drop=True)

    mutated = aligned.copy()
    after_mask = mutated["date"] > origin_date
    for col in ["cbp_intake", "cbp_load", "transfers", "hhs_load", "discharges", "net_flow"]:
        mutated.loc[after_mask & mutated["is_reported"], col] = 999999
    mutated.loc[after_mask, "hhs_load_ffill"] = 999999.0
    mutated.loc[after_mask, "cbp_load_ffill"] = 999999.0

    feats_after = build_feature_matrix(mutated, horizon=7)
    row_after = feats_after.loc[feats_after["date"] == origin_date].reset_index(drop=True)

    pd.testing.assert_frame_equal(row_before, row_after)


def test_no_training_target_overlaps_test_period() -> None:
    """Eligible training rows must satisfy target_end_date <= origin."""
    aligned = _make_sample_aligned()
    origin = pd.Timestamp("2024-02-04")
    target_df = build_target_frame(aligned, target="care_load", horizon=7)
    mask = get_eligible_training_mask(target_df, origin=origin, min_history_days=7)

    assert mask.any()
    eligible_ends = pd.to_datetime(target_df.loc[mask, "target_end_date"])
    assert (eligible_ends <= origin).all()

    # Ensure rows whose target window extends past origin are excluded.
    overlapping = pd.to_datetime(target_df["target_end_date"]) > origin
    assert not (mask & overlapping).any()


def test_targets_respect_reporting_flags() -> None:
    """Care load scores only reported target dates; flow targets average reported days in (t, t+h]."""
    aligned = _make_sample_aligned()
    # 2024-01-12 is a Friday (unreported), 2024-01-11 is Thursday (reported)
    care_1 = build_target_frame(aligned, target="care_load", horizon=1).set_index("origin_date")
    assert not bool(care_1.loc[pd.Timestamp("2024-01-11"), "is_eligible"])  # target is Friday
    assert bool(care_1.loc[pd.Timestamp("2024-01-10"), "is_eligible"])      # target is Thursday

    dis_7 = build_target_frame(aligned, target="discharge_demand", horizon=7).set_index("origin_date")
    t0 = pd.Timestamp("2024-01-10")
    window = aligned[(aligned["date"] > t0) & (aligned["date"] <= t0 + pd.Timedelta(days=7))]
    expected_mean = window.loc[window["is_reported"], "discharges"].astype(float).mean()
    assert np.isclose(dis_7.loc[t0, "y"], expected_mean)


def test_metrics_match_hand_worked_example() -> None:
    """Verify MAE, RMSE, MAPE, Accuracy %, and Skill vs Naive against hand calculations."""
    y_true = [100.0, 200.0]
    y_pred = [110.0, 180.0]
    # Errors: -10, +20 -> abs: 10, 20 -> MAE = 15.0
    # Squared errors: 100, 400 -> mean = 250 -> RMSE = sqrt(250) = 15.8114
    # Pct errors: 10/100=10%, 20/200=10% -> MAPE = 10.0%, Accuracy = 90.0%
    # With naive_mae = 30.0 -> skill = (1 - 15/30)*100 = 50.0%
    m = compute_metrics(y_true, y_pred, naive_mae=30.0)
    assert m["n_scored"] == 2
    assert m["mae"] == pytest.approx(15.0, abs=1e-4)
    assert m["rmse"] == pytest.approx(np.sqrt(250.0), abs=1e-4)
    assert m["mape"] == pytest.approx(10.0, abs=1e-4)
    assert m["forecast_accuracy_pct"] == pytest.approx(90.0, abs=1e-4)
    assert m["skill_vs_naive_pct"] == pytest.approx(50.0, abs=1e-4)


def test_walk_forward_origins_and_baselines() -> None:
    """Naive and moving average produce exact causal point forecasts across identical dates."""
    aligned = _make_sample_aligned()
    origins = generate_walk_forward_origins(
        aligned_df=aligned,
        start_date="2024-01-21",
        end_date_exclusive="2024-02-05",
        step_days=7,
    )
    assert [d.strftime("%Y-%m-%d") for d in origins] == ["2024-01-21", "2024-01-28", "2024-02-04"]

    causal = slice_causal_frame(aligned, origins[0])
    assert causal["date"].max() == origins[0]

    naive = NaiveForecaster().fit(causal, "care_load", 7)
    ma7 = MovingAverageForecaster(window=7).fit(causal, "care_load", 7)
    expected_naive = float(causal.loc[causal["date"] == origins[0], "hhs_load"].iloc[0])
    window = causal.loc[
        (causal["date"] >= origins[0] - pd.Timedelta(days=6)) & causal["is_reported"], "hhs_load"
    ].astype(float)
    assert naive.predict(origins[0]) == expected_naive
    assert ma7.predict(origins[0]) == pytest.approx(window.mean())

    bt = run_walk_forward_backtest(
        aligned_df=aligned,
        models=[NaiveForecaster(), MovingAverageForecaster(7), MovingAverageForecaster(14)],
        targets_config={"care_load": [7], "discharge_demand": [7]},
        walk_forward_start="2024-01-21",
        holdout_start="2024-02-10",
        step_days=7,
        include_holdout=False,
    )
    assert not bt.empty
    summary = summarize_backtest_metrics(bt)
    # Identical n_scored per model within each target-horizon
    counts = summary.groupby(["target", "horizon"])["n_scored"].nunique()
    assert (counts == 1).all()


def test_assign_period_label_separates_boundary_overlap() -> None:
    """Pre-holdout origins whose target reaches holdout are labeled boundary_overlap."""
    assert assign_period_label("2024-06-01", "2025-09-01", "2024-06-08") == "2024_wf"
    assert assign_period_label("2025-08-01", "2025-09-01", "2025-08-29") == "2025_pre_holdout"
    assert assign_period_label("2025-08-25", "2025-09-01", "2025-09-01") == "boundary_overlap"
    assert assign_period_label("2025-09-01", "2025-09-01", "2025-09-08") == "holdout"
