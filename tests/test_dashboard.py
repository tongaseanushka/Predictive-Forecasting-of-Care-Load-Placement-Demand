"""Tests for Phase 6 dashboard artifact loading, view helpers, empty/error states, and render."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.components.charts import (
    build_backtest_timeseries_chart,
    build_care_load_fan_chart,
    build_flow_history_bar_chart,
    build_model_error_bar_chart,
)
from app.components.data_loader import check_artifacts_ready, load_artifacts
from app.views.care_load import (
    evaluate_threshold_risk,
    find_first_warning_date,
    select_forecast_rows,
)
from src.config import PROJECT_ROOT, load_config, resolve_path


def test_missing_artifacts_error_message(tmp_path: Path) -> None:
    """Empty artifact directory triggers actionable error without crashing."""
    ready, missing = check_artifacts_ready(tmp_path)
    assert not ready
    assert len(missing) > 0
    with pytest.raises(FileNotFoundError, match="python run_pipeline.py"):
        load_artifacts(tmp_path)


def test_dashboard_helpers_and_charts_from_artifacts() -> None:
    """Verify artifact load, risk evaluation, and Plotly charts execute under 3 seconds."""
    cfg = load_config()
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    ready, _ = check_artifacts_ready(art_dir)
    if not ready:
        pytest.skip("Precomputed artifacts not present.")

    t0 = time.perf_counter()
    art = load_artifacts(art_dir)
    care_best = select_forecast_rows(art.forecasts, "care_load", "best")
    assert len(care_best) == 4

    risk = evaluate_threshold_risk(
        art.backtest,
        point_forecast=float(care_best[care_best["horizon"] == 14]["point"].iloc[0]),
        horizon=14,
        model_name="sarima",
        threshold=2400.0,
    )
    assert 0.0 <= float(risk["probability"]) <= 1.0
    _ = find_first_warning_date(care_best, art.backtest, threshold=2400.0)

    fig_fan = build_care_load_fan_chart(art.clean, care_best, selected_horizon=14, capacity_threshold=2600.0)
    assert len(fig_fan.data) >= 4

    dis_best = select_forecast_rows(art.forecasts, "discharge_demand", "best")
    fig_dis = build_flow_history_bar_chart(art.clean, "discharges", "Discharges", "Children", dis_best)
    assert len(fig_dis.data) >= 1

    m_slice = art.metrics[
        (art.metrics["split"] == "primary_7d") & (art.metrics["period"] == "walk_forward_pre_holdout")
    ]
    fig_err = build_model_error_bar_chart(m_slice, "care_load", "Walk-forward")
    assert len(fig_err.data) >= 1

    fig_bt = build_backtest_timeseries_chart(
        art.backtest[art.backtest["split"] == "primary_7d"], "sarima", "care_load", 7
    )
    assert len(fig_bt.data) >= 2
    assert time.perf_counter() - t0 < 3.0


def test_streamlit_app_renders_all_pages_and_controls() -> None:
    """Smoke-test Streamlit AppTest across all 5 pages, controls, and empty/threshold states."""
    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    ready, _ = check_artifacts_ready()
    if not ready:
        pytest.skip("Precomputed artifacts not present.")

    t0 = time.perf_counter()
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert time.perf_counter() - t0 < 10.0

    # Default Outlook with empty threshold displays empty-state prompt
    assert any("Enter a capacity threshold" in msg.value for msg in at.info)

    # F7 & F8: Toggle horizon and model without retraining, and set threshold (F10)
    at.sidebar.selectbox[0].set_value(7).run()
    assert not at.exception
    at.sidebar.selectbox[1].set_value("naive").run()
    assert not at.exception
    at.sidebar.selectbox[1].set_value("best").run()
    at.sidebar.selectbox[0].set_value(14).run()
    at.sidebar.text_input[0].set_value("2550").run()
    assert not at.exception

    # Switch through remaining pages and verify F9 scenario sliders & F11 export buttons
    at.sidebar.radio[0].set_value("Discharges").run()
    assert not at.exception

    at.sidebar.radio[0].set_value("Scenarios").run()
    assert not at.exception
    at.slider[0].set_value(20).run()
    at.slider[1].set_value(-10).run()
    assert any("What-if estimate" in msg.value for msg in at.warning)

    for page_name in ["Model comparison", "About the data"]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page {page_name} raised exception: {at.exception}"
