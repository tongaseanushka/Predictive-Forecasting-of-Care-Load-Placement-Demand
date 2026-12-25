"""Plotly figure builders implementing design.md chart standards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.components.theme import TOKENS
from src.models.registry import MODEL_DISPLAY_NAMES


def build_care_load_fan_chart(
    clean_df: pd.DataFrame,
    care_forecasts: pd.DataFrame,
    selected_horizon: int,
    capacity_threshold: float | None = None,
    lookback_days: int = 120,
    scenario_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Build the Care Load forecast fan chart with 80% and 95% intervals.

    - Recorded history stays solid ink with gaps on unreported days (`connectgaps=False`).
    - Vertical dashed line marks where recorded data ends.
    - Forecast line is dashed blue; 80% band is darker than 95% band.
    - Optional capacity threshold line and scenario comparison overlay.
    """
    hist = clean_df.sort_values("date").copy()
    hist["date"] = pd.to_datetime(hist["date"])
    data_end_ts = hist["date"].max()
    cutoff_ts = data_end_ts - pd.Timedelta(days=lookback_days)
    hist = hist[hist["date"] >= cutoff_ts].copy()

    # Keep unreported days as NaN so Plotly renders gaps rather than inventing points.
    hist_y = np.where(hist["is_reported"].astype(bool), hist["hhs_load"].astype(float), np.nan)
    last_reported_val = float(
        hist.loc[hist["is_reported"].astype(bool), "hhs_load"].astype(float).iloc[-1]
    )

    fc = care_forecasts.sort_values("horizon").copy()
    fc_dates = [data_end_ts] + pd.to_datetime(fc["target_end_date"]).tolist()
    fc_points = [last_reported_val] + fc["point"].astype(float).tolist()
    fc_l80 = [last_reported_val] + fc["lower_80"].astype(float).tolist()
    fc_u80 = [last_reported_val] + fc["upper_80"].astype(float).tolist()
    fc_l95 = [last_reported_val] + fc["lower_95"].astype(float).tolist()
    fc_u95 = [last_reported_val] + fc["upper_95"].astype(float).tolist()

    fig = go.Figure()

    # 95% interval band (outer, lighter)
    fig.add_trace(
        go.Scatter(
            x=fc_dates + fc_dates[::-1],
            y=fc_u95 + fc_l95[::-1],
            fill="toself",
            fillcolor=TOKENS["forecast_band_95"],
            line=dict(color="rgba(0,0,0,0)"),
            name="95% range",
            hoverinfo="skip",
        )
    )

    # 80% interval band (inner, darker)
    fig.add_trace(
        go.Scatter(
            x=fc_dates + fc_dates[::-1],
            y=fc_u80 + fc_l80[::-1],
            fill="toself",
            fillcolor=TOKENS["forecast_band_80"],
            line=dict(color="rgba(0,0,0,0)"),
            name="80% range",
            hoverinfo="skip",
        )
    )

    # Recorded history (solid ink with explicit gaps)
    fig.add_trace(
        go.Scatter(
            x=hist["date"],
            y=hist_y,
            mode="lines+markers",
            connectgaps=False,
            line=dict(color=TOKENS["ink"], width=2.2),
            marker=dict(color=TOKENS["ink"], size=4),
            name="Recorded HHS care load",
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Recorded: %{y:,.0f} children<extra></extra>",
        )
    )

    # Forecast line (dashed forecast blue) with rich hover
    custom_hover = [
        [last_reported_val, last_reported_val, last_reported_val, last_reported_val]
    ] + [
        [r["lower_80"], r["upper_80"], r["lower_95"], r["upper_95"]]
        for _, r in fc.iterrows()
    ]
    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=fc_points,
            mode="lines+markers",
            line=dict(color=TOKENS["forecast"], width=2.6, dash="dash"),
            marker=dict(color=TOKENS["forecast"], size=7),
            customdata=custom_hover,
            name="Forecast",
            hovertemplate=(
                "Date: %{x|%Y-%m-%d}<br>"
                "Forecast: %{y:,.0f} children<br>"
                "80% range: %{customdata[0]:,.0f} – %{customdata[1]:,.0f}<br>"
                "95% range: %{customdata[2]:,.0f} – %{customdata[3]:,.0f}<extra></extra>"
            ),
        )
    )

    # Highlight selected horizon point
    sel_row = fc[fc["horizon"] == int(selected_horizon)]
    if not sel_row.empty:
        sr = sel_row.iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[pd.Timestamp(sr["target_end_date"])],
                y=[float(sr["point"])],
                mode="markers",
                marker=dict(
                    color=TOKENS["forecast"],
                    size=11,
                    line=dict(color=TOKENS["paper"], width=2),
                ),
                name=f"Selected ({int(selected_horizon)}d horizon)",
                hovertemplate=(
                    f"Horizon +{int(selected_horizon)}d (%{{x|%Y-%m-%d}})<br>"
                    f"Expected: %{{y:,.0f}} children<br>"
                    f"80% range: {sr['lower_80']:,.0f} – {sr['upper_80']:,.0f}<extra></extra>"
                ),
            )
        )

    # Optional scenario overlay
    if scenario_df is not None and not scenario_df.empty:
        sc = scenario_df.sort_values("horizon").copy()
        sc_dates = [data_end_ts] + pd.to_datetime(sc["target_end_date"]).tolist()
        sc_pts = [last_reported_val] + sc["scenario_point"].astype(float).tolist()
        sc_l80 = [last_reported_val] + sc["scenario_lower_80"].astype(float).tolist()
        sc_u80 = [last_reported_val] + sc["scenario_upper_80"].astype(float).tolist()
        fig.add_trace(
            go.Scatter(
                x=sc_dates + sc_dates[::-1],
                y=sc_u80 + sc_l80[::-1],
                fill="toself",
                fillcolor=TOKENS["scenario_band"],
                line=dict(color="rgba(0,0,0,0)"),
                name="Scenario 80% range",
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sc_dates,
                y=sc_pts,
                mode="lines+markers",
                line=dict(color=TOKENS["scenario"], width=2.5, dash="dot"),
                marker=dict(color=TOKENS["scenario"], size=7),
                name="What-if scenario",
                hovertemplate="Date: %{x|%Y-%m-%d}<br>Scenario: %{y:,.0f} children<extra></extra>",
            )
        )

    # Mark data end date with a vertical line
    fig.add_vline(
        x=data_end_ts.timestamp() * 1000,
        line_width=1.5,
        line_dash="dot",
        line_color=TOKENS["muted_ink"],
    )
    fig.add_annotation(
        x=data_end_ts,
        y=1.02,
        yref="paper",
        text=f"Data ends {data_end_ts.strftime('%Y-%m-%d')}",
        showarrow=False,
        xanchor="right",
        font=dict(size=12, color=TOKENS["muted_ink"]),
    )

    if capacity_threshold is not None:
        fig.add_hline(
            y=float(capacity_threshold),
            line_width=2,
            line_dash="dash",
            line_color=TOKENS["alert"],
            annotation_text=f"Capacity threshold: {capacity_threshold:,.0f}",
            annotation_position="top left",
            annotation_font=dict(color=TOKENS["alert"], size=12),
        )

    fig.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=12, r=18, t=38, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="left", x=0),
        xaxis_title="Date",
        yaxis_title="Children in HHS Care (non-zero axis)",
        hovermode="x unified",
        font=dict(family="Public Sans, sans-serif", color=TOKENS["ink"]),
    )
    return fig


def build_flow_history_bar_chart(
    clean_df: pd.DataFrame,
    column: str,
    title: str,
    y_title: str,
    forecast_rows: pd.DataFrame | None = None,
    lookback_days: int = 60,
) -> go.Figure:
    """Build a zero-based flow bar chart with optional horizon forecast markers."""
    hist = clean_df.sort_values("date").copy()
    hist["date"] = pd.to_datetime(hist["date"])
    end_ts = hist["date"].max()
    hist = hist[hist["date"] > end_ts - pd.Timedelta(days=lookback_days)].copy()
    rep = hist[hist["is_reported"].astype(bool)].copy()

    vals = rep[column].astype(float)
    colors = [
        TOKENS["forecast"] if v >= 0 else TOKENS["watch"] for v in vals
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=rep["date"],
            y=vals,
            marker_color=colors,
            name="Recorded daily value",
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Value: %{y:,.1f}<extra></extra>",
        )
    )

    if forecast_rows is not None and not forecast_rows.empty:
        fc = forecast_rows.sort_values("horizon")
        err_plus = (fc["upper_80"] - fc["point"]).clip(lower=0.0)
        err_minus = (fc["point"] - fc["lower_80"]).clip(lower=0.0)
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(fc["target_end_date"]),
                y=fc["point"].astype(float),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=err_plus.tolist(),
                    arrayminus=err_minus.tolist(),
                    color=TOKENS["forecast"],
                ),
                mode="markers",
                marker=dict(color=TOKENS["forecast"], size=10, symbol="diamond"),
                name="Forecast window mean (80% range)",
                hovertemplate="Window ending %{x|%Y-%m-%d}<br>Forecast mean: %{y:,.1f}/day<extra></extra>",
            )
        )

    fig.add_vline(
        x=end_ts.timestamp() * 1000,
        line_width=1.4,
        line_dash="dot",
        line_color=TOKENS["muted_ink"],
    )

    layout_kwargs: dict[str, object] = dict(
        template="plotly_white",
        title=title,
        height=340,
        margin=dict(l=12, r=18, t=44, b=16),
        xaxis_title="Date",
        yaxis_title=y_title,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        font=dict(family="Public Sans, sans-serif", color=TOKENS["ink"]),
    )
    if column != "net_flow":
        layout_kwargs["yaxis"] = dict(rangemode="tozero")
    else:
        fig.add_hline(y=0, line_width=1, line_color=TOKENS["ink"])

    fig.update_layout(**layout_kwargs)
    return fig


def build_model_error_bar_chart(
    metrics_slice: pd.DataFrame,
    target: str,
    period_label: str,
) -> go.Figure:
    """Compare MAE across models and horizons on identical dates."""
    sub = metrics_slice[metrics_slice["target"] == target].copy()
    sub["model_label"] = sub["model"].map(lambda m: MODEL_DISPLAY_NAMES.get(m, m))

    fig = go.Figure()
    for model_name, grp in sub.groupby("model_label"):
        grp = grp.sort_values("horizon")
        fig.add_trace(
            go.Bar(
                x=[f"+{int(h)}d" for h in grp["horizon"]],
                y=grp["mae"].astype(float),
                name=str(model_name),
                hovertemplate=f"{model_name}<br>Horizon: %{{x}}<br>MAE: %{{y:,.2f}}<extra></extra>",
            )
        )

    fig.update_layout(
        template="plotly_white",
        barmode="group",
        title=f"MAE by Model and Horizon — {target} ({period_label})",
        xaxis_title="Forecast horizon",
        yaxis_title="Mean Absolute Error (MAE)",
        yaxis=dict(rangemode="tozero"),
        height=370,
        margin=dict(l=12, r=18, t=46, b=16),
        font=dict(family="Public Sans, sans-serif", color=TOKENS["ink"]),
    )
    return fig


def build_backtest_timeseries_chart(
    backtest_slice: pd.DataFrame,
    selected_model: str,
    target: str,
    horizon: int,
) -> go.Figure:
    """Plot actual vs backtested point predictions and 80% bounds across walk-forward and holdout."""
    sub = backtest_slice[
        (backtest_slice["target"] == target)
        & (backtest_slice["horizon"] == int(horizon))
        & (backtest_slice["model"] == selected_model)
    ].copy()
    sub["target_end_ts"] = pd.to_datetime(sub["target_end_date"])
    sub = sub.sort_values("target_end_ts")

    fig = go.Figure()
    valid_iv = sub.dropna(subset=["lower_80", "upper_80"])
    if not valid_iv.empty:
        dates_iv = valid_iv["target_end_ts"].tolist()
        fig.add_trace(
            go.Scatter(
                x=dates_iv + dates_iv[::-1],
                y=valid_iv["upper_80"].tolist() + valid_iv["lower_80"].tolist()[::-1],
                fill="toself",
                fillcolor=TOKENS["forecast_band_80"],
                line=dict(color="rgba(0,0,0,0)"),
                name="80% interval",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=sub["target_end_ts"],
            y=sub["y_true"].astype(float),
            mode="lines+markers",
            line=dict(color=TOKENS["ink"], width=2),
            marker=dict(size=4),
            name="Observed actual",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub["target_end_ts"],
            y=sub["y_pred"].astype(float),
            mode="lines+markers",
            line=dict(color=TOKENS["forecast"], width=2, dash="dash"),
            marker=dict(size=5),
            name=MODEL_DISPLAY_NAMES.get(selected_model, selected_model),
        )
    )

    holdout_rows = sub[sub["period"] == "holdout"]
    if not holdout_rows.empty:
        h_start = pd.Timestamp("2025-09-01")
        fig.add_vline(
            x=h_start.timestamp() * 1000,
            line_width=1.5,
            line_dash="dot",
            line_color=TOKENS["watch"],
        )
        fig.add_annotation(
            x=h_start,
            y=1.02,
            yref="paper",
            text="Holdout starts 2025-09-01",
            showarrow=False,
            xanchor="left",
            font=dict(size=12, color=TOKENS["watch"]),
        )

    fig.update_layout(
        template="plotly_white",
        title=f"Backtest Performance: {MODEL_DISPLAY_NAMES.get(selected_model, selected_model)} ({target}, +{horizon}d)",
        xaxis_title="Target date",
        yaxis_title="Value",
        height=380,
        margin=dict(l=12, r=18, t=46, b=16),
        hovermode="x unified",
        font=dict(family="Public Sans, sans-serif", color=TOKENS["ink"]),
    )
    return fig
