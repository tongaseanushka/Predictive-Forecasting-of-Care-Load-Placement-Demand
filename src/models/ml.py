"""Machine learning direct forecasters: Random Forest and Gradient Boosting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.config import load_config
from src.features import build_feature_matrix, build_target_frame
from src.models.base import Forecaster
from src.splits import get_eligible_training_mask


class _DirectMLForecaster(Forecaster):
    """Base direct supervised forecaster trained per (target, horizon).

    For `care_load`, predicts `hhs_load[t + h] - hhs_load_ffill[t]` so tree ensembles
    generalize across level shifts. For flow targets, predicts the window mean directly.
    """

    def __init__(self, name: str, estimator: Any) -> None:
        self.name = name
        self._base_estimator = estimator
        self._cfg = load_config()
        self._pipeline: Pipeline | None = None
        self._feature_cols: list[str] = []
        self._target: str | None = None
        self._horizon: int | None = None
        self._feature_cache_frame: pd.DataFrame | None = None
        self._anchor_by_date: dict[pd.Timestamp, float] = {}

    def _build_features_and_targets(
        self, frame: pd.DataFrame, target: str, horizon: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        feat_cfg = self._cfg["features"]
        feats = build_feature_matrix(
            frame,
            horizon=horizon,
            lag_days=feat_cfg["lag_days"],
            rolling_windows=feat_cfg["rolling_windows"],
            gap_window_days=feat_cfg["gap_window_days"],
        )
        targets = build_target_frame(frame, target=target, horizon=horizon)
        return feats, targets

    def fit_from_precomputed(
        self,
        feats: pd.DataFrame,
        targets: pd.DataFrame,
        origin: pd.Timestamp | str,
        target: str,
        horizon: int,
    ) -> "_DirectMLForecaster":
        """Fit strictly on rows dated <= `origin` using precomputed causal features.

        Because `build_feature_matrix` is strictly causal (row t depends only on <= t),
        slicing precomputed features up to `origin` is identical to recomputing on
        `slice_causal_frame(aligned_df, origin)` while avoiding redundant feature extraction
        across walk-forward origins.
        """
        origin_ts = pd.Timestamp(origin)
        causal_mask = pd.to_datetime(feats["date"]) <= origin_ts
        feats_causal = feats.loc[causal_mask]
        targets_causal = targets.loc[pd.to_datetime(targets["origin_date"]) <= origin_ts]

        eligible_mask = get_eligible_training_mask(targets_causal, origin=origin_ts, min_history_days=14)
        if not eligible_mask.any():
            raise ValueError(
                f"No eligible training rows for ML model '{self.name}' on target '{target}', "
                f"horizon={horizon} up to {origin_ts.date()}."
            )

        feature_cols = [c for c in feats_causal.columns if c != "date"]
        train_x = feats_causal.loc[eligible_mask.to_numpy(), feature_cols].to_numpy(dtype="float64")
        train_y = targets_causal.loc[eligible_mask, "y_delta"].astype("float64").to_numpy()

        pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("model", clone(self._base_estimator)),
            ]
        )
        pipe.fit(train_x, train_y)

        self._pipeline = pipe
        self._feature_cols = feature_cols
        self._target = target
        self._horizon = int(horizon)
        self._feature_cache_frame = feats_causal.set_index("date")
        self._anchor_by_date = dict(
            zip(
                pd.to_datetime(targets_causal["origin_date"]),
                targets_causal["anchor_hhs_load"].astype("float64"),
            )
        )
        return self

    def fit(self, frame: pd.DataFrame, target: str, horizon: int) -> "_DirectMLForecaster":
        if horizon <= 0:
            raise ValueError(f"Horizon must be positive, got {horizon}.")

        df = frame.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        origin_max = df["date"].max()

        feats, targets = self._build_features_and_targets(df, target=target, horizon=horizon)
        return self.fit_from_precomputed(feats, targets, origin=origin_max, target=target, horizon=horizon)

    def predict(self, origin: pd.Timestamp | str) -> float:
        if (
            self._pipeline is None
            or self._feature_cache_frame is None
            or self._target is None
        ):
            raise RuntimeError(f"{self.name} must be fit before calling predict.")

        origin_ts = pd.Timestamp(origin)
        if origin_ts not in self._feature_cache_frame.index:
            raise ValueError(
                f"Origin date {origin_ts.strftime('%Y-%m-%d')} not found in fitted causal frame."
            )

        x_row = self._feature_cache_frame.loc[[origin_ts], self._feature_cols].to_numpy(dtype="float64")
        raw_pred = float(self._pipeline.predict(x_row)[0])

        if self._target == "care_load":
            anchor = self._anchor_by_date[origin_ts]
            val = max(0.0, anchor + raw_pred)
        elif self._target == "discharge_demand":
            val = max(0.0, raw_pred)
        else:
            val = raw_pred
        return float(val)


class RandomForestForecaster(_DirectMLForecaster):
    """Direct Random Forest regressor configured from config.yaml."""

    def __init__(self, random_seed: int | None = None, n_jobs: int = 1) -> None:
        cfg = load_config()
        rf_cfg = cfg["models"]["random_forest"]
        seed = int(cfg["project"]["random_seed"] if random_seed is None else random_seed)
        estimator = RandomForestRegressor(
            n_estimators=int(rf_cfg["n_estimators"]),
            max_depth=int(rf_cfg["max_depth"]),
            min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
            max_features=rf_cfg.get("max_features", 1.0),
            random_state=seed,
            n_jobs=int(n_jobs),
        )
        super().__init__(name="random_forest", estimator=estimator)


class GradientBoostingForecaster(_DirectMLForecaster):
    """Direct Gradient Boosting regressor configured from config.yaml."""

    def __init__(self, random_seed: int | None = None) -> None:
        cfg = load_config()
        gb_cfg = cfg["models"]["gradient_boosting"]
        seed = int(cfg["project"]["random_seed"] if random_seed is None else random_seed)
        estimator = GradientBoostingRegressor(
            n_estimators=int(gb_cfg["n_estimators"]),
            learning_rate=float(gb_cfg["learning_rate"]),
            max_depth=int(gb_cfg["max_depth"]),
            min_samples_leaf=int(gb_cfg["min_samples_leaf"]),
            subsample=float(gb_cfg.get("subsample", 1.0)),
            max_features=gb_cfg.get("max_features", None),
            random_state=seed,
        )
        super().__init__(name="gradient_boosting", estimator=estimator)
