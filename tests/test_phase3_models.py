"""Verification tests for Phase 3 Environmental ML training and evaluation."""

from __future__ import annotations

import pandas as pd

from src.models.baselines import HistoricalGroupBaseline


def test_historical_baseline_fit_predict_and_fallback() -> None:
    train_df = pd.DataFrame({
        "Model": ["M1", "M1", "M2"],
        "Size": ["Large", "Large", "Small"],
        "length": ["Short", "Short", "Short"],
        "y": [10.0, 14.0, 2.0],
    })
    base = HistoricalGroupBaseline(agg="median").fit(train_df, train_df["y"])
    test_df = pd.DataFrame({
        "Model": ["M1", "UnseenModel"],
        "Size": ["Large", "Small"],
        "length": ["Short", "Short"],
    })
    preds = base.predict(test_df)
    assert preds[0] == 12.0
    assert preds[1] == 2.0
