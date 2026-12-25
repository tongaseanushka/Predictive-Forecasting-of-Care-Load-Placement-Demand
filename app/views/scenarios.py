"""What-if Scenarios dashboard view (design.md §2, §6, §8; PRD F9)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.components.charts import build_care_load_fan_chart
from app.components.data_loader import DashboardArtifacts
from app.views.care_load import evaluate_threshold_risk, select_forecast_rows
from src.models.registry import MODEL_DISPLAY_NAMES
from src.scenarios import apply_flow_scenario


def render_scenarios(
    artifacts: DashboardArtifacts,
    cfg: dict[str, Any],
    horizon: int,
    model_choice: str,
    capacity_threshold: float | None,
) -> None:
    """Render interactive transfers/discharges percentage sliders and baseline vs scenario view."""
    data_end = artifacts.kpis.get("data_end_date", "unknown")
    st.markdown(
        f'<div class="uac-page-title">What-if flow scenarios '
        f'<span style="float:right; font-size:14px; font-weight:500; color:#4A5A6A;">'
        f"Data as of {data_end}</span></div>",
        unsafe_allow_html=True,
    )

    scen_cfg = cfg["scenarios"]
    base_flows = artifacts.kpis.get("baseline_flows_14d", {})
    base_t = float(base_flows.get("mean_transfers", 0.0))
    base_d = float(base_flows.get("mean_discharges", 0.0))

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        transfers_pct = st.slider(
            "Change in transfers from CBP (%)",
            min_value=int(scen_cfg["min_pct"]),
            max_value=int(scen_cfg["max_pct"]),
            value=int(scen_cfg["default_pct"]),
            step=5,
            help=f"Recent 14-day reported average: {base_t:.1f} transfers/day.",
        )
    with col_s2:
        discharges_pct = st.slider(
            "Change in HHS discharges / placements (%)",
            min_value=int(scen_cfg["min_pct"]),
            max_value=int(scen_cfg["max_pct"]),
            value=int(scen_cfg["default_pct"]),
            step=5,
            help=f"Recent 14-day reported average: {base_d:.1f} discharges/day.",
        )

    if transfers_pct != 0 or discharges_pct != 0:
        st.warning(
            "What-if estimate. It assumes your change in flows carries straight into census."
        )
    else:
        st.info("Scenario sliders are at 0%. Forecast matches the baseline exactly.")

    care_base = select_forecast_rows(artifacts.forecasts, "care_load", model_choice)
    care_scen = apply_flow_scenario(
        care_base,
        baseline_transfers=base_t,
        baseline_discharges=base_d,
        transfers_pct=transfers_pct,
        discharges_pct=discharges_pct,
    )

    fig = build_care_load_fan_chart(
        clean_df=artifacts.clean,
        care_forecasts=care_base,
        selected_horizon=horizon,
        capacity_threshold=capacity_threshold,
        lookback_days=90,
        scenario_df=care_scen,
    )
    st.plotly_chart(fig, use_container_width=True)

    sel_scen = care_scen[care_scen["horizon"] == int(horizon)]
    if not sel_scen.empty:
        r = sel_scen.iloc[0]
        diff = float(r["scenario_point"]) - float(r["point"])
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Baseline (+{horizon}d)", f"{float(r['point']):,.0f}")
        c2.metric(f"Scenario (+{horizon}d)", f"{float(r['scenario_point']):,.0f}", delta=f"{diff:+,.0f} children")
        if capacity_threshold is not None:
            risk_scen = evaluate_threshold_risk(
                backtest_df=artifacts.backtest,
                point_forecast=float(r["scenario_point"]),
                horizon=int(horizon),
                model_name=str(r["model"]),
                threshold=float(capacity_threshold),
                watch_prob=float(cfg["warnings"]["watch_probability"]),
                alert_prob=float(cfg["warnings"]["alert_probability"]),
            )
            c3.metric(
                f"Scenario breach risk (> {capacity_threshold:,.0f})",
                f"{float(risk_scen['probability']) * 100:.1f}%",
                delta=str(risk_scen["state_label"]),
            )
        else:
            c3.info("Enter a capacity threshold to see breach risk.")

    st.subheader("Baseline vs. scenario table")
    tbl = care_scen[
        [
            "target_end_date",
            "horizon",
            "model",
            "point",
            "scenario_point",
            "scenario_lower_80",
            "scenario_upper_80",
        ]
    ].copy()
    tbl["model"] = tbl["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m))
    tbl["difference"] = tbl["scenario_point"] - tbl["point"]
    for c in ["point", "scenario_point", "difference", "scenario_lower_80", "scenario_upper_80"]:
        tbl[c] = tbl[c].round(1)
    st.dataframe(tbl, use_container_width=True, hide_index=True)

    st.download_button(
        label="Export scenario table (CSV)",
        data=tbl.to_csv(index=False).encode("utf-8"),
        file_name=f"uac_scenario_t{transfers_pct:+d}_d{discharges_pct:+d}_{data_end}.csv",
        mime="text/csv",
    )
