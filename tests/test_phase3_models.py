"""Verification tests for Phase 3 Environmental ML training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.models.baselines import HistoricalGroupBaseline

ROOT = Path(__file__).resolve().parents[1]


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


def test_phase3_artifacts_and_reports_exist() -> None:
    artifact_path = ROOT / "artifacts" / "energy_model.joblib"
    meta_path = ROOT / "artifacts" / "energy_model_metadata.json"
    assert artifact_path.exists()
    assert meta_path.exists()

    payload = joblib.load(artifact_path)
    assert "model" in payload
    assert "conformal_quantiles_90" in payload

    df = pd.read_parquet(ROOT / "data" / "processed" / "features_energy.parquet").tail(20)
    preds = payload["model"].predict(df[payload["feature_cols"]])
    assert len(preds) == 20

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert "best_baseline_test_mae" in meta
    assert "best_ml_test_metrics" in meta

    for rel in (
        "reports/model_comparison.csv",
        "reports/segment_errors.csv",
        "reports/temporal_backtest.csv",
        "reports/uncertainty_calibration.csv",
        "reports/model_card.md",
    ):
        assert (ROOT / rel).exists(), f"Missing {rel}"
