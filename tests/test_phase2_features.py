"""Verification tests for Phase 2 feature engineering and causal splitting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.features.build_features import assert_no_leakage, build_feature_table
from src.features.config import FULL_CAUSAL_FEATURE_COLS, TARGET_ENERGY_COL
from src.features.splits import make_chronological_splits

ROOT = Path(__file__).resolve().parents[1]


def test_no_forbidden_leakage_in_feature_config() -> None:
    assert_no_leakage(FULL_CAUSAL_FEATURE_COLS)
    with pytest.raises(ValueError):
        assert_no_leakage([*FULL_CAUSAL_FEATURE_COLS, "Mean Combined Carbon (gCO2e)"])
    with pytest.raises(ValueError):
        assert_no_leakage([*FULL_CAUSAL_FEATURE_COLS, "GPUs Power Draw"])
    with pytest.raises(ValueError):
        assert_no_leakage([*FULL_CAUSAL_FEATURE_COLS, "Energy Consumption of 1 Billion Prompts (MWh)"])


def test_causal_lags_have_zero_future_or_sameday_leakage() -> None:
    clean_df = pd.read_parquet(ROOT / "data" / "processed" / "environmental_clean.parquet")
    cutoff = pd.Timestamp("2026-06-01")

    full_feats = build_feature_table(clean_df)
    prefix_feats = build_feature_table(clean_df[clean_df["SnapshotDate"] <= cutoff])

    full_prefix = (
        full_feats[full_feats["SnapshotDate"] <= cutoff]
        .sort_values(["SnapshotDate", "Model", "length", TARGET_ENERGY_COL])
        .reset_index(drop=True)
    )
    prefix_sorted = (
        prefix_feats.sort_values(["SnapshotDate", "Model", "length", TARGET_ENERGY_COL])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(full_prefix, prefix_sorted)

    # First observation of any (Model, length) must have no prior observation
    first_obs = full_feats[full_feats["prior_obs_count_model_len"] == 0]
    assert (first_obs["has_prior_obs_model_len"] == 0).all()
    assert first_obs["last_energy_model_len"].isna().all()
    assert first_obs["expanding_mean_energy_model_len"].isna().all()


def test_chronological_splits_disjoint_and_outputs_exist() -> None:
    features_path = ROOT / "data" / "processed" / "features_energy.parquet"
    assert features_path.exists()
    df = pd.read_parquet(features_path)

    train_df, val_df, test_df, bounds = make_chronological_splits(df)
    assert bounds.train_end < bounds.val_start <= bounds.val_end < bounds.test_start
    assert len(train_df) + len(val_df) + len(test_df) == len(df)
    assert set(train_df["SnapshotDate"]).isdisjoint(set(val_df["SnapshotDate"]))
    assert set(val_df["SnapshotDate"]).isdisjoint(set(test_df["SnapshotDate"]))

    manifest = json.loads((ROOT / "reports" / "feature_manifest.json").read_text(encoding="utf-8"))
    assert manifest["output_rows"] == len(df)
    assert manifest["target_col"] == TARGET_ENERGY_COL
