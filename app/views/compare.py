"""Model comparison, empirical coverage, and backtest viewer (design.md §2, PRD F5/F6/F11)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import build_backtest_timeseries_chart, build_model_error_bar_chart
from app.components.data_loader import DashboardArtifacts
from src.models.registry import MODEL_DISPLAY_NAMES


PERIOD_LABELS = {
    "walk_forward_pre_holdout": "Walk-forward pre-holdout (2024–Aug 2025)",
    "holdout": "Untouched holdout (Sep–Dec 2025, calm low-census)",
    "2024_wf": "2024 walk-forward regime",
    "2025_pre_holdout": "2025 pre-holdout regime (Jan–Aug 2025)",
}


def render_model_comparison(artifacts: DashboardArtifacts) -> None:
    """Render walk-forward vs holdout metrics, coverage diagnostics, and backtest charts."""
    data_end = artifacts.kpis.get("data_end_date", "unknown")
    st.markdown(
        f'<div class="uac-page-title">Model comparison &amp; backtest '
        f'<span style="float:right; font-size:14px; font-weight:500; color:#4A5A6A;">'
        f"Data as of {data_end}</span></div>",
        unsafe_allow_html=True,
    )

    st.info(
        "The holdout (Sep–Dec 2025) is a calm, low-census period (2,010–2,484 children). "
        "Walk-forward results across 2024–Aug 2025 are always shown alongside holdout results."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        target = st.selectbox(
            "Target series",
            options=["care_load", "discharge_demand", "net_pressure"],
            format_func=lambda x: {
                "care_load": "Care load (HHS census)",
                "discharge_demand": "Discharge demand (recorded placements)",
                "net_pressure": "Net pressure (transfers - discharges)",
            }[x],
        )
    with c2:
        split = st.selectbox(
            "Evaluation schedule",
            options=["primary_7d", "sensitivity_3d"],
            format_func=lambda s: (
                "Primary 7-day origin step" if s == "primary_7d" else "Sensitivity 3-day origin step"
            ),
        )
    with c3:
        avail_periods = [
            p
            for p in PERIOD_LABELS
            if not artifacts.metrics[
                (artifacts.metrics["split"] == split) & (artifacts.metrics["period"] == p)
            ].empty
        ]
        period = st.selectbox(
            "Evaluation period",
            options=avail_periods,
            format_func=lambda p: PERIOD_LABELS.get(p, p),
        )

    m_slice = artifacts.metrics[
        (artifacts.metrics["split"] == split) & (artifacts.metrics["period"] == period)
    ].copy()

    fig_err = build_model_error_bar_chart(m_slice, target=target, period_label=PERIOD_LABELS.get(period, period))
    st.plotly_chart(fig_err, use_container_width=True)

    # Side-by-side summary comparing walk-forward pre-holdout vs holdout
    st.subheader("Walk-forward vs. holdout metrics and empirical coverage")
    tbl = m_slice[m_slice["target"] == target].copy()
    tbl["model_name"] = tbl["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m))
    cols = [
        "horizon",
        "model_name",
        "n_scored",
        "mae",
        "rmse",
        "mape",
        "forecast_accuracy_pct",
        "skill_vs_naive_pct",
        "coverage_80_pct",
        "coverage_95_pct",
        "monthly_stability_index",
        "robustness_ratio",
    ]
    cols = [c for c in cols if c in tbl.columns]
    disp = tbl[cols].sort_values(["horizon", "mae"]).copy()
    st.dataframe(disp, use_container_width=True, hide_index=True)

    # Dedicated walk-forward vs holdout side-by-side table for selected models
    if split == "primary_7d":
        st.subheader("Frozen selections: walk-forward vs. holdout side-by-side")
        sel_df = pd.DataFrame(artifacts.kpis.get("selected_model_summary", []))
        if not sel_df.empty:
            sel_df["selected_model"] = sel_df["selected_model"].map(
                lambda m: MODEL_DISPLAY_NAMES.get(m, m)
            )
            st.dataframe(sel_df, use_container_width=True, hide_index=True)

    # Interactive backtest series chart
    st.subheader("Out-of-sample backtest trajectory")
    horizons = sorted(tbl["horizon"].unique().tolist())
    models = sorted(tbl["model"].unique().tolist())
    cb1, cb2 = st.columns(2)
    with cb1:
        bt_horizon = st.selectbox("Backtest horizon (days)", options=horizons, index=min(1, len(horizons) - 1))
    with cb2:
        default_m = artifacts.kpis.get("frozen_selections", {}).get(target, {}).get(str(bt_horizon), models[0])
        m_idx = models.index(default_m) if default_m in models else 0
        bt_model = st.selectbox(
            "Backtest model",
            options=models,
            index=m_idx,
            format_func=lambda m: MODEL_DISPLAY_NAMES.get(m, m),
        )

    bt_slice = artifacts.backtest[artifacts.backtest["split"] == split]
    fig_bt = build_backtest_timeseries_chart(bt_slice, selected_model=bt_model, target=target, horizon=bt_horizon)
    st.plotly_chart(fig_bt, use_container_width=True)

    st.download_button(
        label="Export comparison metrics (CSV)",
        data=disp.to_csv(index=False).encode("utf-8"),
        file_name=f"uac_model_comparison_{target}_{period}_{data_end}.csv",
        mime="text/csv",
    )
