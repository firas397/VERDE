"""Verification tests for TTFT Latency ML model and deterministic Carbon/Water calculator."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.impact_calculator import (
    PROVENANCE_CARBON,
    PROVENANCE_WATER_SITE,
    PROVENANCE_WATER_SOURCE,
    compute_impacts_dataframe,
    compute_impacts_row,
)

ROOT = Path(__file__).resolve().parents[1]


def test_impact_calculator_matches_ground_truth_physics() -> None:
    df = (
        pd.read_parquet(ROOT / "data" / "processed" / "environmental_clean.parquet")
        .dropna(subset=["Mean Combined Energy (Wh)"])
        .head(50)
    )
    e = df["Mean Combined Energy (Wh)"]
    out = compute_impacts_dataframe(df, e, e * 0.9, e * 1.1)

    assert np.allclose(out["pred_carbon_gco2e"], df["Mean Combined Carbon (gCO2e)"], atol=1e-6)
    assert np.allclose(out["pred_water_site_ml"], df["Mean Combined Water (Site, mL)"], atol=1e-6)
    assert np.allclose(out["pred_water_source_ml"], df["Mean Combined Water (Source, mL)"], atol=1e-6)
    assert np.allclose(
        out["pred_water_total_ml"],
        df["Mean Combined Water (Site & Source, mL)"],
        atol=1e-6,
    )
    assert (out["provenance_carbon"] == PROVENANCE_CARBON).all()
    assert (out["provenance_water_site"] == PROVENANCE_WATER_SITE).all()
    assert (out["provenance_water_source"] == PROVENANCE_WATER_SOURCE).all()

    single = compute_impacts_row(
        energy_wh=10.0,
        energy_low_wh=9.0,
        energy_high_wh=11.0,
        cif=0.35,
        wue_site=0.3,
        wue_source=3.1,
        pue=1.1,
    )
    assert np.isclose(single.carbon_gco2e, 3.5)
    assert np.isclose(single.water_site_ml, 3.0 / 1.1)
    assert np.isclose(single.water_source_ml, 31.0)
    assert np.isclose(single.water_total_ml, (3.0 / 1.1) + 31.0)


def test_latency_artifacts_and_reports_exist() -> None:
    artifact_path = ROOT / "artifacts" / "latency_model.joblib"
    meta_path = ROOT / "artifacts" / "latency_model_metadata.json"
    assert artifact_path.exists()
    assert meta_path.exists()

    payload = joblib.load(artifact_path)
    assert payload["target_col"] == "First AnswerToken (s)"
    assert payload["unit"] == "s"

    df = pd.read_parquet(ROOT / "data" / "processed" / "features_energy.parquet").tail(20)
    preds = np.clip(payload["model"].predict(df[payload["feature_cols"]]), 0.0, None)
    assert len(preds) == 20
    assert (preds >= 0).all()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["target_col"] == "First AnswerToken (s)"
    for rel in (
        "reports/latency_model_comparison.csv",
        "reports/latency_segment_errors.csv",
        "reports/latency_temporal_backtest.csv",
        "reports/latency_uncertainty_calibration.csv",
    ):
        assert (ROOT / rel).exists(), f"Missing {rel}"
