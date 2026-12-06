"""Naive historical baselines computed strictly on training observations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class HistoricalGroupBaseline(BaseEstimator, RegressorMixin):
    """Predict target using historical mean or median per (Model, length) with fallbacks."""

    def __init__(self, agg: str = "median") -> None:
        if agg not in ("mean", "median"):
            raise ValueError(f"agg must be 'mean' or 'median', got {agg!r}")
        self.agg = agg

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "HistoricalGroupBaseline":
        work = X[["Model", "Size", "length"]].copy()
        work["_y"] = np.asarray(y, dtype=float)

        fn = self.agg
        self.model_len_map_ = work.groupby(["Model", "length"])["_y"].agg(fn).to_dict()
        self.size_len_map_ = work.groupby(["Size", "length"])["_y"].agg(fn).to_dict()
        self.len_map_ = work.groupby("length")["_y"].agg(fn).to_dict()
        self.global_stat_ = float(work["_y"].agg(fn))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = np.empty(len(X), dtype=float)
        models = X["Model"].to_numpy()
        sizes = X["Size"].to_numpy()
        lengths = X["length"].to_numpy()

        for i, (m, s, l) in enumerate(zip(models, sizes, lengths)):
            val = self.model_len_map_.get((m, l))
            if val is None:
                val = self.size_len_map_.get((s, l))
            if val is None:
                val = self.len_map_.get(l, self.global_stat_)
            preds[i] = val
        return preds
