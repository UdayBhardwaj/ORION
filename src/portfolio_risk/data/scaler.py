"""Leakage-free feature standardization.

The cardinal sin of time-series ML is fitting any transform on data the model
won't have seen at prediction time. ``FeatureScaler`` fits its mean/std on a
training slice *only* and applies those frozen statistics to val/test — this is
what keeps walk-forward evaluation honest. Targets (returns) are left in their
natural units so VaR/CVaR come out in return units.
"""
from __future__ import annotations

import numpy as np


class FeatureScaler:
    """Standardize features using statistics estimated on the training slice."""

    def __init__(self, eps: float = 1e-8):
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "FeatureScaler":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0, keepdims=True)
        self.std_ = X.std(axis=0, keepdims=True) + self.eps
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("FeatureScaler.transform called before fit")
        return ((np.asarray(X, dtype=float) - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
