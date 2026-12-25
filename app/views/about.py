"""About the data: reporting gaps, definitions, data quality flags, and limitations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.data_loader import DashboardArtifacts


def render_about_data(artifacts: DashboardArtifacts) -> None:
    """Render data quality diagnostics, column definitions, and ethical/methodological limits."""
    qr = artifacts.quality_report
    manifest = artifacts.manifest
    data_end = artifacts.kpis.get("data_end_date", "unknown")

    st.markdown(
        f'<div class="uac-page-title">About the data &amp; methodology '
        f'<span style="float:right; font-size:14px; font-weight:500; color:#4A5A6A;">'
        f"Data as of {data_end}</span></div>",
        unsafe_allow_html=True,
    )

    dr = qr.get("date_range", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reported days", f"{dr.get('reported_days', 'n/a')}")
    c2.metric("Missing calendar days", f"{dr.get('missing_days', 'n/a')}")
    c3.metric("Coverage", f"{dr.get('reporting_coverage_pct', 'n/a')}%")
    c4.metric("Transfers > CBP load flags", f"{qr.get('transfers_gt_cbp_load_count', 'n/a')}")

    st.subheader("Column definitions")
    defs = pd.DataFrame(
        [
            {"Column": "cbp_intake", "Source header": "Children apprehended and placed in CBP custody*", "Type": "Daily flow", "Notes": "Meaning of asterisk is not documented in source."},
            {"Column": "cbp_load", "Source header": "Children in CBP custody", "Type": "Daily stock", "Notes": "Forward-filled causally for lag features only."},
            {"Column": "transfers", "Source header": "Children transferred out of CBP custody", "Type": "Daily flow", "Notes": "Never filled on unreported days; 86 rows exceed cbp_load (flagged, unaltered)."},
            {"Column": "hhs_load", "Source header": "Children in HHS Care", "Type": "Daily stock (target)", "Notes": "Primary care load target; scored only on reported target dates."},
            {"Column": "discharges", "Source header": "Children discharged from HHS Care", "Type": "Daily flow", "Notes": "Recorded placements out of HHS care, not unmet placement demand."},
        ]
    )
    st.dataframe(defs, use_container_width=True, hide_index=True)

    st.subheader("Reporting gaps and flow-to-census reconciliation")
    col_a, col_b = st.columns(2)
    with col_a:
        dow = qr.get("day_of_week_counts", {})
        if dow:
            dow_df = pd.DataFrame([{"Day of week": k, "Reports": v} for k, v in dow.items()])
            st.markdown("**Observed reports by weekday** (predominantly Sun–Thu; 0 Saturdays):")
            st.dataframe(dow_df, use_container_width=True, hide_index=True)

    with col_b:
        rec = qr.get("flow_reconciliation", {}).get("by_year", {})
        if rec:
            rec_rows = [{"Year": yr, **vals} for yr, vals in rec.items()]
            st.markdown("**Consecutive-day flow vs. census agreement (±5 children):**")
            st.dataframe(pd.DataFrame(rec_rows), use_container_width=True, hide_index=True)

    st.subheader("Limitations and ethical guardrails")
    st.markdown(
        """
        - **Regime shift:** HHS care load dropped from 11,516 in Dec 2023 to 1,972–2,484 in late 2025. Expanding historical residual intervals from 2024–2025 are conservative (100% holdout coverage vs. 80% nominal).
        - **No capacity column:** The source file has no bed-capacity limit, so breach probabilities require a user-entered threshold.
        - **Recorded placements vs. demand:** Discharges measure completed placements, not unmet placement demand.
        - **What-if scenarios:** Scenario overlays add expected net flow changes directly to baseline forecasts and are not fitted causal policy models.
        - **Aggregate scope only:** Forecasts support operational planning and must never be used for decisions about any individual child.
        """
    )

    if manifest:
        st.subheader("Run provenance")
        st.json(manifest)
