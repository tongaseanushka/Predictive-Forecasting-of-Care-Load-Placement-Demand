"""Visual tokens and CSS styling helpers matching design.md."""

from __future__ import annotations

import streamlit as st


TOKENS = {
    "ink": "#1B2A3A",
    "muted_ink": "#4A5A6A",
    "paper": "#FFFFFF",
    "mist": "#EEF2F5",
    "border": "#D5DEE5",
    "forecast": "#1F5FA8",
    "forecast_band_80": "rgba(31, 95, 168, 0.28)",
    "forecast_band_95": "rgba(31, 95, 168, 0.13)",
    "scenario": "#0F766E",
    "scenario_band": "rgba(15, 118, 110, 0.18)",
    "watch": "#A66300",
    "watch_bg": "#FEF5E7",
    "alert": "#B3261E",
    "alert_bg": "#FDECEA",
    "low": "#1B5E20",
    "low_bg": "#EBF5EE",
}


def apply_design_system() -> None:
    """Inject Public Sans typography, colors, tabular numerals, and accessible panel styles."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Public Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {TOKENS['ink']};
            background-color: {TOKENS['paper']};
        }}

        [data-testid="stSidebar"] {{
            background-color: {TOKENS['mist']};
            border-right: 1px solid {TOKENS['border']};
        }}

        h1, .uac-page-title {{
            font-size: 28px !important;
            font-weight: 700 !important;
            line-height: 1.25 !important;
            color: {TOKENS['ink']} !important;
            margin-bottom: 0.25rem !important;
        }}

        .uac-status-sentence {{
            font-size: 20px;
            font-weight: 600;
            line-height: 1.4;
            color: {TOKENS['ink']};
            background-color: {TOKENS['mist']};
            border-left: 4px solid {TOKENS['forecast']};
            padding: 0.9rem 1.1rem;
            border-radius: 6px;
            margin: 0.5rem 0 1rem 0;
        }}

        .uac-panel {{
            background-color: {TOKENS['mist']};
            border: 1px solid {TOKENS['border']};
            border-radius: 8px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.75rem;
        }}

        .uac-badge-low {{
            display: inline-block;
            background-color: {TOKENS['low_bg']};
            color: {TOKENS['low']};
            border: 1px solid {TOKENS['low']};
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            font-weight: 600;
            font-size: 14px;
        }}

        .uac-badge-watch {{
            display: inline-block;
            background-color: {TOKENS['watch_bg']};
            color: {TOKENS['watch']};
            border: 1px solid {TOKENS['watch']};
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            font-weight: 600;
            font-size: 14px;
        }}

        .uac-badge-high {{
            display: inline-block;
            background-color: {TOKENS['alert_bg']};
            color: {TOKENS['alert']};
            border: 1px solid {TOKENS['alert']};
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            font-weight: 600;
            font-size: 14px;
        }}

        .uac-caption {{
            font-size: 13px;
            color: {TOKENS['muted_ink']};
            line-height: 1.45;
        }}

        table, [data-testid="stDataFrame"] {{
            font-variant-numeric: tabular-nums;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
