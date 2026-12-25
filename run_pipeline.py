"""End-to-end offline forecasting pipeline generating all artifacts/."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config, resolve_path
from src.evaluate import run_walk_forward_backtest, summarize_backtest_metrics
from src.ingest import run_ingest
from src.intervals import (
    add_causal_intervals_to_backtest,
    compute_forecast_intervals,
    summarize_interval_coverage,
)
from src.kpis import (
    classify_net_pressure_trend,
    compute_forecast_stability_index,
    compute_model_robustness,
    compute_surge_lead_time,
)
from src.models.registry import get_model_factories
from src.scenarios import get_recent_baseline_flows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_code_version(project_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=project_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except (subprocess.SubprocessError, OSError):
        pass
    return "0.1.0"


def generate_operational_forecasts(
    aligned_df: pd.DataFrame,
    backtest_df: pd.DataFrame,
    cfg: dict[str, Any],
    frozen_selections: dict[str, dict[int, str]],
) -> pd.DataFrame:
    """Fit every model on all historical data up to data_end_date and generate forecasts + intervals."""
    origin_ts = pd.to_datetime(aligned_df["date"]).max()
    origin_str = origin_ts.strftime("%Y-%m-%d")
    targets_cfg: dict[str, list[int]] = {
        "care_load": [int(h) for h in cfg["targets"]["care_load"]["horizons"]],
        "discharge_demand": [int(h) for h in cfg["targets"]["discharge_demand"]["horizons"]],
        "net_pressure": [int(h) for h in cfg["targets"]["net_pressure"]["horizons"]],
    }
    levels = tuple(float(x) for x in cfg["intervals"]["levels"])

    primary_bt = backtest_df[backtest_df["split"] == "primary_7d"].copy()
    primary_bt["_end_ts"] = pd.to_datetime(primary_bt["target_end_date"])

    rows: list[dict[str, Any]] = []
    for factory in get_model_factories(cfg):
        model = factory()
        for target, horizons in targets_cfg.items():
            for h in horizons:
                model.fit(aligned_df, target=target, horizon=h)
                point = float(model.predict(origin_ts))

                past_res = primary_bt[
                    (primary_bt["target"] == target)
                    & (primary_bt["horizon"] == h)
                    & (primary_bt["model"] == model.name)
                    & (primary_bt["_end_ts"] <= origin_ts)
                ]["residual"].to_numpy(dtype="float64")
                past_res = past_res[~np.isnan(past_res)]

                bounds = compute_forecast_intervals(
                    point=point,
                    residuals=past_res,
                    target=target,
                    levels=(levels[0], levels[1]),
                )
                is_sel = frozen_selections.get(target, {}).get(int(h)) == model.name
                rows.append(
                    {
                        "origin_date": origin_str,
                        "target_end_date": (origin_ts + pd.Timedelta(days=h)).strftime("%Y-%m-%d"),
                        "target": target,
                        "model": model.name,
                        "horizon": int(h),
                        "point": round(point, 4),
                        "lower_95": bounds["lower_95"],
                        "lower_80": bounds["lower_80"],
                        "upper_80": bounds["upper_80"],
                        "upper_95": bounds["upper_95"],
                        "n_residuals": int(len(past_res)),
                        "is_selected": bool(is_sel),
                    }
                )

    return pd.DataFrame(rows).sort_values(["target", "horizon", "model"]).reset_index(drop=True)


def run_pipeline(
    config_path: Path | str | None = None,
    include_sensitivity: bool = True,
) -> dict[str, Any]:
    """Execute ingestion, walk-forward + holdout backtests, intervals, KPIs, and forecast artifacts."""
    t_start = time.perf_counter()
    cfg = load_config(config_path)
    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    raw_csv_path = resolve_path(cfg["paths"]["raw_csv"])

    # Normalize frozen selections keys to int horizons
    raw_sel = cfg.get("frozen_selections", {})
    frozen_selections: dict[str, dict[int, str]] = {
        str(t): {int(h): str(m) for h, m in hmap.items()}
        for t, hmap in raw_sel.items()
    }

    # 1. Ingest, validate, and align calendar
    ingest_res = run_ingest(config_path=config_path, write_outputs=True)
    aligned_df = ingest_res.aligned
    clean_out = aligned_df.copy()
    clean_out["date"] = clean_out["date"].dt.strftime("%Y-%m-%d")
    clean_out.to_csv(artifacts_dir / "clean.csv", index=False)

    with (artifacts_dir / "data_quality_report.json").open("w", encoding="utf-8") as fh:
        json.dump(ingest_res.quality_report, fh, indent=2)

    # 2. Expanding walk-forward + untouched holdout backtest (7-day step)
    targets_cfg: dict[str, list[int]] = {
        "care_load": [int(h) for h in cfg["targets"]["care_load"]["horizons"]],
        "discharge_demand": [int(h) for h in cfg["targets"]["discharge_demand"]["horizons"]],
        "net_pressure": [int(h) for h in cfg["targets"]["net_pressure"]["horizons"]],
    }
    factories = get_model_factories(cfg)
    val_cfg = cfg["validation"]

    bt_primary = run_walk_forward_backtest(
        aligned_df=aligned_df,
        models=factories,
        targets_config=targets_cfg,
        walk_forward_start=val_cfg["walk_forward_start"],
        holdout_start=val_cfg["holdout_start"],
        step_days=int(val_cfg["step_days"]),
        include_holdout=True,
        split_label="primary_7d",
        n_jobs=int(val_cfg.get("n_jobs", -1)),
    )

    bt_frames = [bt_primary]
    if include_sensitivity:
        bt_sens = run_walk_forward_backtest(
            aligned_df=aligned_df,
            models=factories,
            targets_config=targets_cfg,
            walk_forward_start=val_cfg["walk_forward_start"],
            holdout_start=val_cfg["holdout_start"],
            step_days=int(val_cfg["sensitivity_step_days"]),
            include_holdout=False,
            split_label="sensitivity_3d",
            n_jobs=int(val_cfg.get("n_jobs", -1)),
        )
        bt_frames.append(bt_sens)

    bt_all = pd.concat(bt_frames, ignore_index=True)

    # 3. Causal residual intervals & coverage checks
    levels = tuple(float(x) for x in cfg["intervals"]["levels"])
    bt_with_iv = add_causal_intervals_to_backtest(
        bt_all,
        min_residuals=5,
        levels=(levels[0], levels[1]),
        residual_source_split=None,
    )
    bt_with_iv.to_csv(artifacts_dir / "backtest.csv", index=False)

    # 4. Metrics, coverage, stability, and holdout robustness
    # Keep pre-holdout summary strictly disjoint from holdout target dates (exclude boundary_overlap)
    bt_pre_holdout = bt_with_iv[bt_with_iv["period"].isin(["2024_wf", "2025_pre_holdout"])].copy()
    metrics_wf_overall = summarize_backtest_metrics(bt_pre_holdout, group_by_period=False)
    metrics_wf_overall.insert(1, "period", "walk_forward_pre_holdout")

    bt_for_period_summary = bt_with_iv[bt_with_iv["period"] != "boundary_overlap"].copy()
    metrics_by_period = summarize_backtest_metrics(bt_for_period_summary, group_by_period=True)

    cov_wf_overall = summarize_interval_coverage(bt_pre_holdout, group_by_period=False)
    cov_wf_overall.insert(1, "period", "walk_forward_pre_holdout")
    cov_by_period = summarize_interval_coverage(bt_for_period_summary, group_by_period=True)

    metrics_combined = pd.concat([metrics_wf_overall, metrics_by_period], ignore_index=True)
    cov_combined = pd.concat([cov_wf_overall, cov_by_period], ignore_index=True)

    metrics_full = pd.merge(
        metrics_combined,
        cov_combined,
        on=["split", "period", "target", "horizon", "model"],
        how="left",
    )

    stability_df = compute_forecast_stability_index(bt_pre_holdout)
    robustness_df = compute_model_robustness(
        metrics_wf_overall, metrics_by_period, split="primary_7d"
    )

    metrics_full = pd.merge(
        metrics_full,
        stability_df[["split", "target", "horizon", "model", "stability_index", "monthly_stability_index"]],
        on=["split", "target", "horizon", "model"],
        how="left",
    )
    metrics_full = pd.merge(
        metrics_full,
        robustness_df[["target", "horizon", "model", "robustness_ratio"]],
        on=["target", "horizon", "model"],
        how="left",
    )
    metrics_full.to_csv(artifacts_dir / "metrics.csv", index=False)
    cov_combined.to_csv(artifacts_dir / "coverage.csv", index=False)

    # 5. Live forecasts from data end date
    forecasts_df = generate_operational_forecasts(
        aligned_df=aligned_df,
        backtest_df=bt_with_iv,
        cfg=cfg,
        frozen_selections=frozen_selections,
    )
    forecasts_df.to_csv(artifacts_dir / "forecasts.csv", index=False)

    # 6. KPI summary JSON (PRD §6 & §7 checks + baseline flows + illustrative surge checks)
    holdout_metrics = metrics_full[
        (metrics_full["split"] == "primary_7d") & (metrics_full["period"] == "holdout")
    ].copy()

    selected_summary: list[dict[str, Any]] = []
    for target, hmap in frozen_selections.items():
        for h, sel_model in hmap.items():
            ho_row = holdout_metrics[
                (holdout_metrics["target"] == target)
                & (holdout_metrics["horizon"] == h)
                & (holdout_metrics["model"] == sel_model)
            ]
            wf_row = metrics_full[
                (metrics_full["split"] == "primary_7d")
                & (metrics_full["period"] == "walk_forward_pre_holdout")
                & (metrics_full["target"] == target)
                & (metrics_full["horizon"] == h)
                & (metrics_full["model"] == sel_model)
            ]
            fc_row = forecasts_df[
                (forecasts_df["target"] == target)
                & (forecasts_df["horizon"] == h)
                & (forecasts_df["model"] == sel_model)
            ]
            selected_summary.append(
                {
                    "target": target,
                    "horizon": int(h),
                    "selected_model": sel_model,
                    "wf_mae": float(wf_row["mae"].iloc[0]) if not wf_row.empty else None,
                    "wf_skill_vs_naive_pct": (
                        float(wf_row["skill_vs_naive_pct"].iloc[0]) if not wf_row.empty else None
                    ),
                    "wf_coverage_80_pct": (
                        float(wf_row["coverage_80_pct"].iloc[0]) if not wf_row.empty else None
                    ),
                    "holdout_mae": float(ho_row["mae"].iloc[0]) if not ho_row.empty else None,
                    "holdout_skill_vs_naive_pct": (
                        float(ho_row["skill_vs_naive_pct"].iloc[0]) if not ho_row.empty else None
                    ),
                    "holdout_coverage_80_pct": (
                        float(ho_row["coverage_80_pct"].iloc[0]) if not ho_row.empty else None
                    ),
                    "holdout_coverage_95_pct": (
                        float(ho_row["coverage_95_pct"].iloc[0]) if not ho_row.empty else None
                    ),
                    "stability_index": (
                        float(wf_row["stability_index"].iloc[0]) if not wf_row.empty else None
                    ),
                    "robustness_ratio": (
                        float(ho_row["robustness_ratio"].iloc[0]) if not ho_row.empty else None
                    ),
                    "latest_point_forecast": (
                        float(fc_row["point"].iloc[0]) if not fc_row.empty else None
                    ),
                }
            )

    # Check PRD §7 criteria explicitly
    care_7 = next((r for r in selected_summary if r["target"] == "care_load" and r["horizon"] == 7), {})
    care_14 = next((r for r in selected_summary if r["target"] == "care_load" and r["horizon"] == 14), {})

    # Illustrative backtest surge lead-time checks across historical capacity levels
    alert_prob = float(cfg["warnings"]["alert_probability"])
    surge_checks = [
        compute_surge_lead_time(
            backtest_df=bt_with_iv,
            aligned_df=aligned_df,
            threshold=float(thr),
            model=frozen_selections["care_load"][7],
            split="primary_7d",
            alert_prob=alert_prob,
        )
        for thr in [2400, 6200, 7500, 9000]
    ]

    baseline_flows = get_recent_baseline_flows(aligned_df, lookback_days=14)
    net_7_fc = next(
        (r["latest_point_forecast"] for r in selected_summary if r["target"] == "net_pressure" and r["horizon"] == 7),
        0.0,
    )

    kpis_payload: dict[str, Any] = {
        "data_end_date": ingest_res.quality_report["date_range"]["end"],
        "holdout_start_date": val_cfg["holdout_start"],
        "baseline_flows_14d": {k: round(v, 2) for k, v in baseline_flows.items()},
        "latest_net_pressure_7d_label": classify_net_pressure_trend(float(net_7_fc or 0.0)),
        "frozen_selections": frozen_selections,
        "selected_model_summary": selected_summary,
        "prd_success_criteria": {
            "care_load_7d_beats_naive_by_10pct_holdout": (
                (care_7.get("holdout_skill_vs_naive_pct") or -999) >= 10.0
            ),
            "care_load_14d_beats_naive_by_10pct_holdout": (
                (care_14.get("holdout_skill_vs_naive_pct") or -999) >= 10.0
            ),
            "care_load_7d_80pct_coverage_in_75_85_holdout": (
                75.0 <= (care_7.get("holdout_coverage_80_pct") or -1) <= 85.0
            ),
            "care_load_14d_80pct_coverage_in_75_85_holdout": (
                75.0 <= (care_14.get("holdout_coverage_80_pct") or -1) <= 85.0
            ),
        },
        "illustrative_surge_lead_time_checks": surge_checks,
    }
    with (artifacts_dir / "kpis.json").open("w", encoding="utf-8") as fh:
        json.dump(kpis_payload, fh, indent=2)

    elapsed = round(time.perf_counter() - t_start, 2)
    manifest = {
        "raw_csv_path": str(cfg["paths"]["raw_csv"]),
        "raw_csv_sha256": _sha256_file(raw_csv_path),
        "data_start_date": ingest_res.quality_report["date_range"]["start"],
        "data_end_date": ingest_res.quality_report["date_range"]["end"],
        "reported_rows": ingest_res.quality_report["reported_rows"],
        "calendar_days": ingest_res.quality_report["date_range"]["calendar_days"],
        "code_version": _get_code_version(PROJECT_ROOT),
        "random_seed": int(cfg["project"]["random_seed"]),
        "include_sensitivity": bool(include_sensitivity),
        "frozen_selections": frozen_selections,
        "run_timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "runtime_seconds": elapsed,
    }
    with (artifacts_dir / "manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    return {
        "manifest": manifest,
        "kpis": kpis_payload,
        "forecasts_rows": int(len(forecasts_df)),
        "backtest_rows": int(len(bt_with_iv)),
        "metrics_rows": int(len(metrics_full)),
    }


def main() -> None:
    """CLI entry point for generating all forecasting artifacts."""
    parser = argparse.ArgumentParser(description="Run offline UAC forecasting pipeline.")
    parser.add_argument(
        "--skip-sensitivity",
        action="store_true",
        help="Skip the 3-day origin-step sensitivity pass (for quick local debugging).",
    )
    args = parser.parse_args()
    summary = run_pipeline(include_sensitivity=not args.skip_sensitivity)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
