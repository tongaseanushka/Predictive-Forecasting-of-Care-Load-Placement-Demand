"""Discharges (recorded placements) and net pressure view (design.md §2, PRD F3/F4/F11)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import build_flow_history_bar_chart
from app.components.data_loader import DashboardArtifacts
from app.views.care_load import select_forecast_rows
from src.kpis import classify_net_pressure_trend
from src.models.registry import MODEL_DISPLAY_NAMES


def render_discharges(
    artifacts: DashboardArtifacts,
    model_choice: str,
) -> None:
    """Render 7-day and 14-day placement demand and net pressure forecasts."""
    data_end = artifacts.kpis.get("data_end_date", "unknown")
    st.markdown(
        f'<div class="uac-page-title">Placement demand &amp; net flows '
        f'<span style="float:right; font-size:14px; font-weight:500; color:#4A5A6A;">'
        f"Data as of {data_end}</span></div>",
        unsafe_allow_html=True,
    )

    st.info(
        "Discharges are recorded placements out of HHS care, not total unmet placement demand. "
        "Unreported days (typically Fridays and Saturdays) are never filled in."
    )

    dis_fc = select_forecast_rows(artifacts.forecasts, "discharge_demand", model_choice)
    net_fc = select_forecast_rows(artifacts.forecasts, "net_pressure", model_choice)

    c1, c2, c3, c4 = st.columns(4)
    for col, h, label in [(c1, 7, "7-day placements"), (c2, 14, "14-day placements")]:
        row = dis_fc[dis_fc["horizon"] == h]
        with col:
            if not row.empty:
                r = row.iloc[0]
                st.metric(
                    label=f"{label} (per report day)",
                    value=f"{float(r['point']):.1f}",
                    delta=f"80%: {float(r['lower_80']):.1f}–{float(r['upper_80']):.1f}",
                )

    for col, h, label in [(c3, 7, "7-day net pressure"), (c4, 14, "14-day net pressure")]:
        row = net_fc[net_fc["horizon"] == h]
        with col:
            if not row.empty:
                r = row.iloc[0]
                trend = classify_net_pressure_trend(float(r["point"]))
                st.metric(
                    label=f"{label} (transfers - discharges)",
                    value=f"{float(r['point']):+.1f}/day",
                    delta=f"Trend: {trend}",
                )

    fig_dis = build_flow_history_bar_chart(
        clean_df=artifacts.clean,
        column="discharges",
        title="Recorded Discharges (Placements) — Last 60 Days & 7d/14d Forecast",
        y_title="Children discharged per reported day",
        forecast_rows=dis_fc,
        lookback_days=60,
    )
    st.plotly_chart(fig_dis, use_container_width=True)

    fig_net = build_flow_history_bar_chart(
        clean_df=artifacts.clean,
        column="net_flow",
        title="Net Pressure (Transfers minus Discharges) — Last 60 Days & 7d/14d Forecast",
        y_title="Net children per reported day",
        forecast_rows=net_fc,
        lookback_days=60,
    )
    st.plotly_chart(fig_net, use_container_width=True)

    st.subheader("Discharge & net pressure forecast table")
    combined = pd.concat([dis_fc, net_fc], ignore_index=True)
    combined["model"] = combined["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m))
    disp_cols = [
        "target",
        "origin_date",
        "target_end_date",
        "horizon",
        "model",
        "point",
        "lower_80",
        "upper_80",
        "lower_95",
        "upper_95",
    ]
    out_tbl = combined[disp_cols].copy()
    for c in ["point", "lower_80", "upper_80", "lower_95", "upper_95"]:
        out_tbl[c] = out_tbl[c].round(2)
    st.dataframe(out_tbl, use_container_width=True, hide_index=True)

    st.download_button(
        label="Export placement & net pressure forecasts (CSV)",
        data=out_tbl.to_csv(index=False).encode("utf-8"),
        file_name=f"uac_discharges_net_pressure_{data_end}.csv",
        mime="text/csv",
    )
