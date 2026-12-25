"""Outlook default dashboard view (design.md §2 & §3)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.components.charts import build_care_load_fan_chart
from app.components.data_loader import DashboardArtifacts
from app.views.care_load import (
    evaluate_threshold_risk,
    find_first_warning_date,
    select_forecast_rows,
)
from src.kpis import classify_net_pressure_trend
from src.models.registry import MODEL_DISPLAY_NAMES


def render_outlook(
    artifacts: DashboardArtifacts,
    cfg: dict[str, Any],
    horizon: int,
    model_choice: str,
    capacity_threshold: float | None,
) -> None:
    """Render the default Outlook view answering 'how many, how sure, and do we need to act?'."""
    data_end = artifacts.kpis.get("data_end_date", "unknown")
    st.markdown(
        f'<div class="uac-page-title">UAC care outlook '
        f'<span style="float:right; font-size:14px; font-weight:500; color:#4A5A6A;">'
        f"Data as of {data_end}</span></div>",
        unsafe_allow_html=True,
    )

    care_fc = select_forecast_rows(artifacts.forecasts, "care_load", model_choice)
    sel_row = care_fc[care_fc["horizon"] == int(horizon)]
    if sel_row.empty:
        st.warning("No care load forecast available for the selected horizon and model.")
        return

    sr = sel_row.iloc[0]
    pt = int(round(float(sr["point"])))
    low80 = int(round(float(sr["lower_80"])))
    high80 = int(round(float(sr["upper_80"])))
    low95 = int(round(float(sr["lower_95"])))
    high95 = int(round(float(sr["upper_95"])))
    model_used = MODEL_DISPLAY_NAMES.get(str(sr["model"]), str(sr["model"]))

    status_text = (
        f"In {int(horizon)} days, about {pt:,} children are expected in HHS care "
        f"(80% range {low80:,} to {high80:,})."
    )
    st.markdown(
        f'<div class="uac-status-sentence">{status_text}'
        f'<div class="uac-caption" style="margin-top:0.35rem;">'
        f"Target date: {sr['target_end_date']} | Model: {model_used} | "
        f"95% range: {low95:,} to {high95:,} children</div></div>",
        unsafe_allow_html=True,
    )

    fig = build_care_load_fan_chart(
        clean_df=artifacts.clean,
        care_forecasts=care_fc,
        selected_horizon=horizon,
        capacity_threshold=capacity_threshold,
        lookback_days=120,
    )
    st.plotly_chart(fig, use_container_width=True)

    col_left, col_right = st.columns(2)
    watch_p = float(cfg["warnings"]["watch_probability"])
    alert_p = float(cfg["warnings"]["alert_probability"])

    with col_left:
        st.subheader("Chance of exceeding limit")
        if capacity_threshold is None:
            st.info("Enter a capacity threshold to see breach risk.")
        else:
            risk = evaluate_threshold_risk(
                backtest_df=artifacts.backtest,
                point_forecast=float(sr["point"]),
                horizon=int(horizon),
                model_name=str(sr["model"]),
                threshold=float(capacity_threshold),
                watch_prob=watch_p,
                alert_prob=alert_p,
            )
            prob_pct = float(risk["probability"]) * 100.0
            badge_cls = f"uac-badge-{risk['state_key']}"
            first_warn = find_first_warning_date(
                care_forecasts=care_fc,
                backtest_df=artifacts.backtest,
                threshold=float(capacity_threshold),
                alert_prob=alert_p,
                watch_prob=watch_p,
            )
            warn_line = (
                f"First elevated warning horizon: <strong>{first_warn['target_end_date']}</strong> "
                f"(+{first_warn['horizon']}d, {first_warn['state_label']})."
                if first_warn is not None
                else "No forecast horizon reaches Watch or Alert threshold."
            )
            st.markdown(
                f"""
                <div class="uac-panel">
                  <span class="{badge_cls}">{risk['state_label']}</span>
                  <div style="font-size:24px; font-weight:700; margin-top:0.5rem;">
                    {prob_pct:.1f}% probability &gt; {capacity_threshold:,.0f}
                  </div>
                  <div class="uac-caption" style="margin-top:0.35rem;">
                    Based on {risk['n_residuals']} historical out-of-sample residuals at +{horizon} days.<br/>
                    {warn_line}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_right:
        st.subheader("Net pressure and trend")
        net_fc = select_forecast_rows(artifacts.forecasts, "net_pressure", model_choice)
        net_h = 7 if int(horizon) in (1, 7) else 14
        net_row = net_fc[net_fc["horizon"] == net_h]
        if net_row.empty:
            net_row = net_fc.iloc[[0]]
        nr = net_row.iloc[0]
        net_val = float(nr["point"])
        trend_label = classify_net_pressure_trend(net_val)
        net_model = MODEL_DISPLAY_NAMES.get(str(nr["model"]), str(nr["model"]))

        dis_fc = select_forecast_rows(artifacts.forecasts, "discharge_demand", model_choice)
        dis_row = dis_fc[dis_fc["horizon"] == net_h]
        dis_text = (
            f"{float(dis_row.iloc[0]['point']):.1f} children/reporting day"
            if not dis_row.empty
            else "n/a"
        )
        st.markdown(
            f"""
            <div class="uac-panel">
              <div style="font-size:15px; font-weight:600;">
                Next {int(nr['horizon'])} days (transfers minus discharges):
                <span style="text-transform:uppercase;">{trend_label}</span>
              </div>
              <div style="font-size:24px; font-weight:700; margin-top:0.35rem;">
                {net_val:+.1f} children / reporting day
              </div>
              <div class="uac-caption" style="margin-top:0.35rem;">
                80% range: {float(nr['lower_80']):+.1f} to {float(nr['upper_80']):+.1f} ({net_model})<br/>
                Expected recorded placements (discharges): {dis_text}.<br/>
                <em>Note: Discharges represent recorded placements, not unmet demand.</em>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Care load forecast table")
    table_df = care_fc[
        ["origin_date", "target_end_date", "horizon", "model", "point", "lower_80", "upper_80", "lower_95", "upper_95"]
    ].copy()
    table_df["model"] = table_df["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m))
    for c in ["point", "lower_80", "upper_80", "lower_95", "upper_95"]:
        table_df[c] = table_df[c].round(1)
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Export care load forecast (CSV)",
        data=csv_bytes,
        file_name=f"uac_care_load_forecast_{data_end}.csv",
        mime="text/csv",
    )

    st.caption(
        "Aggregate program data only. Forecasts include empirical uncertainty ranges and are not "
        "a basis for decisions about any individual child."
    )
