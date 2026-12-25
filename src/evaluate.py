"""Forecast evaluation metrics and parallel walk-forward backtest runner."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.config import load_config
from src.features import build_feature_matrix, build_target_frame
from src.models.base import Forecaster
from src.models.ml import _DirectMLForecaster
from src.splits import generate_walk_forward_origins, slice_causal_frame


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    naive_mae: float | None = None,
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, Forecast Accuracy (%), and Skill vs Naive (%).

    Raises ValueError if inputs have mismatched lengths or zero valid pairs.
    """
    yt = np.asarray(y_true, dtype="float64")
    yp = np.asarray(y_pred, dtype="float64")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch between y_true {yt.shape} and y_pred {yp.shape}.")
    valid = ~np.isnan(yt) & ~np.isnan(yp)
    if not np.any(valid):
        raise ValueError("Cannot compute metrics with zero valid non-NaN prediction pairs.")

    yt = yt[valid]
    yp = yp[valid]
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    nonzero = np.abs(yt) > 1e-9
    if np.any(nonzero):
        mape = float(np.mean(np.abs(err[nonzero]) / np.abs(yt[nonzero])) * 100.0)
        accuracy_pct = float(100.0 - mape)
    else:
        mape = float("nan")
        accuracy_pct = float("nan")

    skill_vs_naive_pct = float("nan")
    if naive_mae is not None and not np.isnan(naive_mae) and naive_mae > 1e-9:
        skill_vs_naive_pct = float((1.0 - mae / naive_mae) * 100.0)

    return {
        "n_scored": int(len(yt)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4) if not np.isnan(mape) else float("nan"),
        "forecast_accuracy_pct": round(accuracy_pct, 4) if not np.isnan(accuracy_pct) else float("nan"),
        "skill_vs_naive_pct": (
            round(skill_vs_naive_pct, 4) if not np.isnan(skill_vs_naive_pct) else float("nan")
        ),
    }


def assign_period_label(
    origin_date: pd.Timestamp | str,
    holdout_start: str | pd.Timestamp,
    target_end_date: pd.Timestamp | str | None = None,
) -> str:
    """Assign human-readable period label for regime-aware error reporting.

    Origins starting on/after `holdout_start` are labeled `holdout`.
    Pre-holdout origins whose target window extends into `holdout_start` are labeled
    `boundary_overlap` so `walk_forward_pre_holdout` stays strictly disjoint from holdout dates.
    """
    ts = pd.Timestamp(origin_date)
    holdout_ts = pd.Timestamp(holdout_start)
    if ts >= holdout_ts:
        return "holdout"
    if target_end_date is not None and pd.Timestamp(target_end_date) >= holdout_ts:
        return "boundary_overlap"
    if ts.year <= 2024:
        return "2024_wf"
    return "2025_pre_holdout"


def _evaluate_model_target(
    model_factory: Callable[[], Forecaster],
    aligned_df: pd.DataFrame,
    target: str,
    horizons: list[int],
    all_origins: list[pd.Timestamp],
    holdout_start: str,
    include_holdout: bool,
    split_label: str,
    feat_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run one model sequentially across origins for a given target and all its horizons.

    Iterating `origin -> horizon` lets stateful/cached statistical models like SARIMA fit
    once per `(origin, target)` and serve every horizon without redundant Kalman filtering.
    """
    model = model_factory()
    holdout_ts = pd.Timestamp(holdout_start)
    is_ml = isinstance(model, _DirectMLForecaster)

    # Precompute strictly causal features and target frames per horizon once.
    target_frames: dict[int, pd.DataFrame] = {}
    target_by_origin: dict[int, pd.DataFrame] = {}
    feats_by_horizon: dict[int, pd.DataFrame] = {}
    for h in horizons:
        tf = build_target_frame(aligned_df, target=target, horizon=h)
        target_frames[h] = tf
        target_by_origin[h] = tf.set_index("origin_date")
        if is_ml:
            feats_by_horizon[h] = build_feature_matrix(
                aligned_df,
                horizon=h,
                lag_days=feat_cfg["lag_days"],
                rolling_windows=feat_cfg["rolling_windows"],
                gap_window_days=feat_cfg["gap_window_days"],
            )

    rows: list[dict[str, Any]] = []
    for origin in all_origins:
        eligible_horizons: list[int] = []
        for h in horizons:
            t_idx = target_by_origin[h]
            if origin not in t_idx.index:
                continue
            r = t_idx.loc[origin]
            if not bool(r["is_eligible"]):
                continue
            if (not include_holdout) and (pd.Timestamp(r["target_end_date"]) >= holdout_ts):
                continue
            eligible_horizons.append(h)

        if not eligible_horizons:
            continue

        causal_frame = None if is_ml else slice_causal_frame(aligned_df, origin)

        for h in eligible_horizons:
            r = target_by_origin[h].loc[origin]
            y_true = float(r["y"])
            target_end_date = pd.Timestamp(r["target_end_date"])
            period = assign_period_label(origin, holdout_start, target_end_date=target_end_date)

            if is_ml:
                model.fit_from_precomputed(
                    feats_by_horizon[h],
                    target_frames[h],
                    origin=origin,
                    target=target,
                    horizon=h,
                )
            else:
                assert causal_frame is not None
                model.fit(causal_frame, target=target, horizon=h)

            y_pred = float(model.predict(origin))
            rows.append(
                {
                    "split": split_label,
                    "period": period,
                    "origin_date": origin.strftime("%Y-%m-%d"),
                    "target_end_date": target_end_date.strftime("%Y-%m-%d"),
                    "target": target,
                    "horizon": int(h),
                    "model": model.name,
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "residual": y_true - y_pred,
                    "abs_error": abs(y_true - y_pred),
                }
            )
    return rows


def run_walk_forward_backtest(
    aligned_df: pd.DataFrame,
    models: list[Forecaster] | list[Callable[[], Forecaster]],
    targets_config: dict[str, list[int]],
    walk_forward_start: str,
    holdout_start: str,
    step_days: int = 7,
    include_holdout: bool = False,
    split_label: str = "primary_7d",
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Run expanding-window walk-forward evaluation across models, targets, and horizons.

    All models are scored on identical eligible origin dates for each (target, horizon).
    Accepts either Forecaster instances (used sequentially when `n_jobs == 1`) or callables
    returning fresh Forecaster instances (enabling safe parallel execution across `(model, target)`).
    """
    end_excl = None if include_holdout else holdout_start
    all_origins = generate_walk_forward_origins(
        aligned_df=aligned_df,
        start_date=walk_forward_start,
        end_date_exclusive=end_excl,
        step_days=step_days,
    )
    feat_cfg = load_config()["features"]

    factories: list[Callable[[], Forecaster]] = []
    for item in models:
        if callable(item) and not isinstance(item, Forecaster):
            factories.append(item)
        elif isinstance(item, Forecaster):
            # Capture instance in closure when running sequentially (n_jobs == 1),
            # or rebuild via type if parallelized without explicit factory.
            factories.append(lambda m=item: m)
        else:
            raise TypeError(f"Expected Forecaster or factory callable, got {type(item)}.")

    tasks: list[tuple[Callable[[], Forecaster], str, list[int]]] = []
    for factory in factories:
        sample = factory()
        if isinstance(sample, _DirectMLForecaster):
            for target, horizons in targets_config.items():
                for h in horizons:
                    tasks.append((factory, target, [h]))
        else:
            for target, horizons in targets_config.items():
                tasks.append((factory, target, horizons))

    if n_jobs == 1:
        batches = [
            _evaluate_model_target(
                model_factory=f,
                aligned_df=aligned_df,
                target=t,
                horizons=hs,
                all_origins=all_origins,
                holdout_start=holdout_start,
                include_holdout=include_holdout,
                split_label=split_label,
                feat_cfg=feat_cfg,
            )
            for f, t, hs in tasks
        ]
    else:
        import os

        env_vars = {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        prev_env = {k: os.environ.get(k) for k in env_vars}
        os.environ.update(env_vars)
        try:
            batches = Parallel(n_jobs=n_jobs, prefer="processes")(
                delayed(_evaluate_model_target)(
                    model_factory=f,
                    aligned_df=aligned_df,
                    target=t,
                    horizons=hs,
                    all_origins=all_origins,
                    holdout_start=holdout_start,
                    include_holdout=include_holdout,
                    split_label=split_label,
                    feat_cfg=feat_cfg,
                )
                for f, t, hs in tasks
            )
        finally:
            for k, old_v in prev_env.items():
                if old_v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = old_v

    records = [row for batch in batches for row in batch]
    if not records:
        return pd.DataFrame()
    return (
        pd.DataFrame(records)
        .sort_values(["split", "target", "horizon", "origin_date", "model"])
        .reset_index(drop=True)
    )


def summarize_backtest_metrics(
    backtest_df: pd.DataFrame,
    group_by_period: bool = False,
) -> pd.DataFrame:
    """Aggregate backtest rows into MAE, RMSE, MAPE, Accuracy %, and Skill vs Naive %."""
    if backtest_df.empty:
        return pd.DataFrame()

    group_cols = ["split", "target", "horizon", "model"]
    if group_by_period:
        group_cols = ["split", "period", "target", "horizon", "model"]

    naive_cols = [c for c in group_cols if c != "model"]
    naive_sub = backtest_df[backtest_df["model"] == "naive"]
    naive_maes: dict[tuple[Any, ...], float] = {}
    for key, grp in naive_sub.groupby(naive_cols):
        key_tuple = key if isinstance(key, tuple) else (key,)
        naive_maes[key_tuple] = float(np.mean(np.abs(grp["y_true"] - grp["y_pred"])))

    summary_rows: list[dict[str, Any]] = []
    for key, grp in backtest_df.groupby(group_cols):
        key_tuple = key if isinstance(key, tuple) else (key,)
        row_meta = dict(zip(group_cols, key_tuple))
        naive_key = tuple(row_meta[c] for c in naive_cols)
        metrics = compute_metrics(
            grp["y_true"],
            grp["y_pred"],
            naive_mae=naive_maes.get(naive_key),
        )
        summary_rows.append({**row_meta, **metrics})

    return pd.DataFrame(summary_rows).sort_values(group_cols).reset_index(drop=True)
