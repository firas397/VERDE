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


class PersistenceBaseline(BaseEstimator, RegressorMixin):
    """Predict the latest observed target for each model and length."""

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "PersistenceBaseline":
        work = X[["Model", "API ID", "Size", "length", "SnapshotDate"]].copy()
        work["_y"] = np.asarray(y, dtype=float)
        work["SnapshotDate"] = pd.to_datetime(work["SnapshotDate"])
        daily = (
            work.groupby(["Model", "API ID", "Size", "length", "SnapshotDate"], as_index=False)["_y"]
            .mean()
            .sort_values("SnapshotDate")
        )
        self.latest_model_api_length_ = (
            daily.groupby(["Model", "API ID", "length"], as_index=False)
            .tail(1)
            .set_index(["Model", "API ID", "length"])["_y"]
            .to_dict()
        )
        self.latest_model_length_ = (
            daily.groupby(["Model", "length", "SnapshotDate"], as_index=False)["_y"]
            .mean()
            .sort_values("SnapshotDate")
            .groupby(["Model", "length"], as_index=False)
            .tail(1)
            .set_index(["Model", "length"])["_y"]
            .to_dict()
        )
        self.size_length_map_ = daily.groupby(["Size", "length"])["_y"].median().to_dict()
        self.length_map_ = daily.groupby("length")["_y"].median().to_dict()
        self.global_stat_ = float(daily["_y"].median())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = np.empty(len(X), dtype=float)
        models = X["Model"].to_numpy()
        api_ids = X["API ID"].to_numpy()
        sizes = X["Size"].to_numpy()
        lengths = X["length"].to_numpy()
        for i, (model, api_id, size, length) in enumerate(zip(models, api_ids, sizes, lengths)):
            value = self.latest_model_api_length_.get((model, api_id, length))
            if value is None:
                value = self.latest_model_length_.get((model, length))
            if value is None:
                value = self.size_length_map_.get((size, length))
            if value is None:
                value = self.length_map_.get(length, self.global_stat_)
            preds[i] = value
        return preds
