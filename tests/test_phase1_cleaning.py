"""Verification tests for Phase 1 audit & cleaning pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data.clean import clean_dataset, load_raw_dataset
from src.data.schema import DUPLICATE_KEY_COLS, PERCENTAGE_QUALITY_COLS

ROOT = Path(__file__).resolve().parents[1]


def test_clean_dataset_idempotent_and_schema() -> None:
    raw_df = load_raw_dataset(ROOT / "data" / "raw" / "master_environmental_dataset.csv")
    clean_1, _ = clean_dataset(raw_df)
    clean_2, _ = clean_dataset(raw_df)

    pd.testing.assert_frame_equal(clean_1, clean_2)
    assert clean_1.shape == (59926, 108)
    assert "Chatbot Arena" not in clean_1.columns
    assert pd.api.types.is_datetime64_any_dtype(clean_1["SnapshotDate"])
    assert pd.api.types.is_integer_dtype(clean_1["ContextWindow"])

    for col in PERCENTAGE_QUALITY_COLS:
        assert pd.api.types.is_float_dtype(clean_1[col]), f"{col} should be float64"
        valid = clean_1[col].dropna()
        assert (valid >= 0).all() and (valid <= 100).all(), f"{col} out of [0, 100]"

    assert pd.api.types.is_float_dtype(clean_1["ArtificialAnalysisOmniscience Index"])
    assert (clean_1["ArtificialAnalysisOmniscience Index"] < 0).any()

    for col in ("MedianTokens/s", "P25Tokens/s", "P5Tokens/s", "P75Tokens/s", "P95Tokens/s"):
        assert pd.api.types.is_float_dtype(clean_1[col]), f"{col} should be float64"
        assert (clean_1[col].dropna() > 1000).any(), f"{col} should preserve >1000 comma values"


def test_phase1_outputs_exist_and_pass_checks() -> None:
    parquet_path = ROOT / "data" / "processed" / "environmental_clean.parquet"
    assert parquet_path.exists()

    df = pd.read_parquet(parquet_path)
    assert df.shape == (59926, 108)
    assert df.duplicated(subset=list(DUPLICATE_KEY_COLS), keep=False).sum() == 1020

    data_dict = pd.read_csv(ROOT / "reports" / "data_dictionary.csv")
    assert len(data_dict) == 109
    assert (data_dict["recommended_role"] != "review").all()

    assert (ROOT / "reports" / "missing_values.csv").exists()
    assert (ROOT / "reports" / "duplicate_audit.csv").exists()
    assert (ROOT / "reports" / "eda_summary.html").exists()

    checks = json.loads((ROOT / "reports" / "quality_checks.json").read_text(encoding="utf-8"))
    phys = checks["physical_verification"]
    assert phys["carbon_eq_cif_times_energy_max_abs_err"] < 1e-6
    assert phys["water_source_eq_wue_source_times_energy_max_abs_err"] < 1e-6
    assert phys["water_site_eq_wue_site_times_energy_div_pue_max_abs_err"] < 1e-6
