from __future__ import annotations

import pandas as pd

from src.evaluation.backtest import (
    _origin_features,
    calibrate_horizon_intervals,
    summarize_horizon_forecasts,
)
from src.models.baselines import PersistenceBaseline


def _snapshot(date: str, energy: float, latency: float) -> dict[str, object]:
    return {
        "SnapshotDate": date,
        "Model": "Model A",
        "API ID": "model-a",
        "Size": "Large",
        "length": "Short",
        "Mean Combined Energy (Wh)": energy,
        "First AnswerToken (s)": latency,
        "MedianTokens/s": 20.0 + energy,
        "Artificial Analysis Intelligence Index": 50.0 + energy,
        "snapshot_month": 1,
        "last_energy_model_len": -1.0,
        "last_ttft_model_len": -1.0,
        "days_since_last_obs_model_len": -1.0,
        "prior_obs_count_model_len": -1,
    }


def test_horizon_features_use_only_observations_available_at_origin() -> None:
    history = pd.DataFrame([
        _snapshot("2026-01-01", 10.0, 0.4),
        _snapshot("2026-01-11", 20.0, 0.5),
    ])
    target = pd.DataFrame([
        {
            "SnapshotDate": "2026-02-10",
            "Model": "Model A",
            "API ID": "model-a",
            "Size": "Large",
            "length": "Short",
            "Mean Combined Energy (Wh)": 999.0,
            "First AnswerToken (s)": 999.0,
        }
    ])
    feature_cols = [
        "Model",
        "API ID",
        "Size",
        "length",
        "snapshot_month",
        "last_energy_model_len",
        "last_ttft_model_len",
        "days_since_last_obs_model_len",
        "prior_obs_count_model_len",
    ]

    features, matched_target = _origin_features(history, target, feature_cols)

    assert matched_target["Mean Combined Energy (Wh)"].iloc[0] == 999.0
    assert features["snapshot_month"].iloc[0] == 2
    assert features["last_energy_model_len"].iloc[0] == 20.0
    assert features["last_ttft_model_len"].iloc[0] == 0.5
    assert features["days_since_last_obs_model_len"].iloc[0] == 30
    assert features["prior_obs_count_model_len"].iloc[0] == 2


def test_persistence_baseline_uses_last_observed_value() -> None:
    history = pd.DataFrame([
        _snapshot("2026-01-01", 10.0, 0.4),
        _snapshot("2026-01-11", 20.0, 0.5),
    ])
    baseline = PersistenceBaseline().fit(history, history["Mean Combined Energy (Wh)"])
    future = pd.DataFrame([{
        "Model": "Model A",
        "API ID": "model-a",
        "Size": "Large",
        "length": "Short",
    }])

    assert baseline.predict(future).tolist() == [20.0]


def test_horizon_intervals_calibrate_short_on_earlier_origins() -> None:
    predictions = pd.DataFrame([
        {"origin_date": "2026-01-01", "horizon_days": 30, "length": "Short", "model": "ML", "actual": 9.0, "prediction": 10.0, "residual": -1.0},
        {"origin_date": "2026-02-01", "horizon_days": 30, "length": "Short", "model": "ML", "actual": 11.0, "prediction": 10.0, "residual": 1.0},
        {"origin_date": "2026-03-01", "horizon_days": 30, "length": "Short", "model": "ML", "actual": 10.0, "prediction": 10.0, "residual": 0.0},
        {"origin_date": "2026-04-01", "horizon_days": 30, "length": "Short", "model": "ML", "actual": 12.0, "prediction": 10.0, "residual": 2.0},
    ])

    summary, quantiles = calibrate_horizon_intervals(
        predictions,
        calibration_fraction=0.5,
        minimum_calibration_rows=2,
    )

    assert quantiles["30"]["ML"]["Short"]["calibration_rows"] == 2.0
    assert summary.loc[summary["length"] == "Short", "evaluation_rows"].sum() == 2
    assert (summary.loc[summary["length"] == "Short", "empirical_coverage"] < 1).any()
    metrics = summarize_horizon_forecasts(predictions)
    assert metrics.loc[metrics["length"] == "ALL", "n"].sum() == 4
