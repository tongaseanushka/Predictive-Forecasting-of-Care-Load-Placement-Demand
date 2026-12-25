"""Tests for Phase 4 statistical and ML models (causality, determinism, delta prediction)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ingest import align_calendar
from src.models.ml import GradientBoostingForecaster, RandomForestForecaster
from src.models.statistical import ExponentialSmoothingForecaster, SARIMAForecaster
from src.splits import slice_causal_frame


def _make_longer_aligned(n_days: int = 90) -> pd.DataFrame:
    """Create a synthetic 90-day reported dataset with Friday/Saturday gaps."""
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    for idx, d in enumerate(dates):
        if d.dayofweek in (4, 5):
            continue
        rows.append(
            {
                "date": d,
                "cbp_intake": 20 + (idx % 7),
                "cbp_load": 80 + (idx % 10),
                "transfers": 30 + (idx % 5),
                "hhs_load": 3000 + 8 * idx + (idx % 4),
                "discharges": 25 + (idx % 6),
                "flag_transfers_gt_cbp_load": False,
            }
        )
    return align_calendar(pd.DataFrame(rows))


def test_statistical_models_fit_and_predict_causally() -> None:
    """SARIMA and Exponential Smoothing produce finite forecasts without future leakage."""
    aligned = _make_longer_aligned(90)
    origin = pd.Timestamp("2024-03-10")
    causal_a = slice_causal_frame(aligned, origin)

    mutated = aligned.copy()
    mutated.loc[mutated["date"] > origin, "hhs_load"] = 999999
    mutated.loc[mutated["date"] > origin, "hhs_load_ffill"] = 999999.0
    causal_b = slice_causal_frame(mutated, origin)

    for model_a, model_b in [
        (
            SARIMAForecaster(
                order_grid=[(1, 1, 0)],
                seasonal_order_grid=[(0, 0, 0, 7)],
                maxiter=25,
            ),
            SARIMAForecaster(
                order_grid=[(1, 1, 0)],
                seasonal_order_grid=[(0, 0, 0, 7)],
                maxiter=25,
            ),
        ),
        (ExponentialSmoothingForecaster(), ExponentialSmoothingForecaster()),
    ]:
        for target, horizon in [("care_load", 7), ("discharge_demand", 7), ("net_pressure", 7)]:
            pa = model_a.fit(causal_a, target, horizon).predict(origin)
            pb = model_b.fit(causal_b, target, horizon).predict(origin)
            assert np.isfinite(pa)
            assert pa == pytest.approx(pb, rel=1e-9, abs=1e-9)
            if target in {"care_load", "discharge_demand"}:
                assert pa >= 0.0


def test_ml_models_deterministic_and_delta_anchored() -> None:
    """Random Forest and Gradient Boosting are deterministic with fixed seed and anchored to origin level."""
    aligned = _make_longer_aligned(90)
    origin = pd.Timestamp("2024-03-10")
    causal = slice_causal_frame(aligned, origin)

    for cls in (RandomForestForecaster, GradientBoostingForecaster):
        m1 = cls(random_seed=42).fit(causal, "care_load", 7)
        m2 = cls(random_seed=42).fit(causal, "care_load", 7)
        p1 = m1.predict(origin)
        p2 = m2.predict(origin)
        assert np.isfinite(p1)
        assert p1 == pytest.approx(p2, rel=1e-12, abs=1e-12)
        # Delta prediction keeps forecast near the origin care load (~3550), not collapsed
        origin_load = float(causal.loc[causal["date"] == origin, "hhs_load_ffill"].iloc[0])
        assert abs(p1 - origin_load) < 1000.0

        for target in ("discharge_demand", "net_pressure"):
            pf = cls(random_seed=42).fit(causal, target, 7).predict(origin)
            assert np.isfinite(pf)


def test_ml_precomputed_matches_causal_slice_exactly() -> None:
    """Verify fast precomputed slicing matches per-origin slice_causal_frame bit-for-bit."""
    from src.features import build_feature_matrix, build_target_frame

    aligned = _make_longer_aligned(90)
    origin = pd.Timestamp("2024-03-10")
    causal = slice_causal_frame(aligned, origin)

    feats_full = build_feature_matrix(aligned, horizon=7)
    targets_full = build_target_frame(aligned, target="care_load", horizon=7)

    m_direct = GradientBoostingForecaster(random_seed=42).fit(causal, "care_load", 7)
    m_precomp = GradientBoostingForecaster(random_seed=42).fit_from_precomputed(
        feats_full, targets_full, origin=origin, target="care_load", horizon=7
    )
    assert m_direct.predict(origin) == pytest.approx(m_precomp.predict(origin), rel=1e-12, abs=1e-12)


def test_sarima_stationarity_prevents_explosive_forecast() -> None:
    """Regression test: SARIMA on 2025-03-10 care_load remains bounded with stationarity enforced."""
    from src.config import load_config, resolve_path
    from src.ingest import run_ingest

    cfg = load_config()
    if not resolve_path(cfg["paths"]["raw_csv"]).exists():
        pytest.skip("Raw CSV not present.")

    aligned = run_ingest(write_outputs=False).aligned
    origin = pd.Timestamp("2025-03-10")
    causal = slice_causal_frame(aligned, origin)
    sarima = SARIMAForecaster()
    pred = sarima.fit(causal, "care_load", 28).predict(origin)
    assert np.isfinite(pred)
    assert 500.0 <= pred <= 5000.0
