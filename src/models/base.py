"""Common forecasting model interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Forecaster(ABC):
    """Unified interface implemented by every baseline, statistical, and ML model."""

    name: str

    @abstractmethod
    def fit(self, frame: pd.DataFrame, target: str, horizon: int) -> "Forecaster":
        """Fit model using strictly causal rows contained in `frame`."""

    @abstractmethod
    def predict(self, origin: pd.Timestamp | str) -> float:
        """Return a scalar point forecast at the specified `origin` date."""
