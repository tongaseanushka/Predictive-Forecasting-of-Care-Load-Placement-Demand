"""Streamlit application entry point (reads precomputed artifacts only)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.data_loader import DashboardArtifacts, check_artifacts_ready, load_artifacts
from app.components.theme import apply_design_system
from app.views.about import render_about_data
from app.views.compare import render_model_comparison
from app.views.discharge import render_discharges
from app.views.overview import render_outlook
from app.views.scenarios import render_scenarios
from src.config import load_config, resolve_path
from src.models.registry import MODEL_DISPLAY_NAMES


@st.cache_data(show_spinner=False)
def _cached_load(artifacts_dir: str) -> DashboardArtifacts:
    return load_artifacts(artifacts_dir)


def main() -> None:
    """Configure sidebar controls and render the selected dashboard view."""
    st.set_page_config(
        page_title="UAC Care & Placement Forecast",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_design_system()

    cfg = load_config()
    art_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    ready, _ = check_artifacts_ready(art_dir)
    if not ready:
        st.error("No forecasts found. Run `python run_pipeline.py`.")
        return

    artifacts = _cached_load(str(art_dir))

    with st.sidebar:
        st.markdown("### UAC Forecast Controls")
        page = st.radio(
            "Pages",
            options=[
                "Outlook",
                "Discharges",
                "Scenarios",
                "Model comparison",
                "About the data",
            ],
            index=0,
        )

        horizons = [int(h) for h in cfg["targets"]["care_load"]["horizons"]]
        horizon = st.selectbox(
            "Horizon (days)",
            options=horizons,
            index=horizons.index(14) if 14 in horizons else 0,
        )

        avail_models = sorted(artifacts.forecasts["model"].unique().tolist())
        model_options = ["best"] + avail_models
        model_choice = st.selectbox(
            "Model",
            options=model_options,
            index=0,
            format_func=lambda m: (
                "Best (by backtest)" if m == "best" else MODEL_DISPLAY_NAMES.get(m, m)
            ),
        )

        default_thr = cfg["warnings"].get("default_capacity_threshold")
        thr_text = st.text_input(
            "Capacity threshold (children)",
            value="" if default_thr is None else str(int(default_thr)),
            placeholder="Leave blank or enter e.g. 2600",
        )
        capacity_threshold: float | None = None
        if thr_text.strip():
            try:
                parsed_thr = float(thr_text.strip().replace(",", ""))
                if parsed_thr <= 0:
                    st.warning("Capacity threshold must be positive.")
                else:
                    capacity_threshold = parsed_thr
            except ValueError:
                st.warning("Enter a valid numeric capacity threshold (e.g. 2600).")

        st.markdown("---")
        st.caption(f"Data as of: **{artifacts.kpis.get('data_end_date', 'n/a')}**")
        st.caption(f"Code version: `{artifacts.manifest.get('code_version', 'n/a')}`")

    if page == "Outlook":
        render_outlook(artifacts, cfg, horizon, model_choice, capacity_threshold)
    elif page == "Discharges":
        render_discharges(artifacts, model_choice)
    elif page == "Scenarios":
        render_scenarios(artifacts, cfg, horizon, model_choice, capacity_threshold)
    elif page == "Model comparison":
        render_model_comparison(artifacts)
    else:
        render_about_data(artifacts)


if __name__ == "__main__":
    main()
