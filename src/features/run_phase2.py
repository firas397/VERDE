"""Phase 2 entrypoint: generate leakage-free ML feature table and manifest."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.features.build_features import build_feature_table
from src.features.config import (
    CATEGORICAL_METADATA_FEATURES,
    CAUSAL_LAG_FEATURES,
    ENGINEERED_STATIC_NUMERIC_FEATURES,
    FORBIDDEN_SAME_ROW_LEAKAGE_COLS,
    FULL_CAUSAL_FEATURE_COLS,
    NUMERIC_METADATA_FEATURES,
    STATIC_FEATURE_COLS,
    TARGET_ENERGY_COL,
)
from src.features.splits import make_chronological_splits


def run_phase2(project_root: Path | None = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[2]
    clean_path = root / "data" / "processed" / "environmental_clean.parquet"
    features_path = root / "data" / "processed" / "features_energy.parquet"
    manifest_path = root / "reports" / "feature_manifest.json"

    clean_df = pd.read_parquet(clean_path)
    feat_df = build_feature_table(clean_df)

    # Keep targets, lag-history inputs, infrastructure factors, and model features.
    # Raw lag-history inputs are not included in FULL_CAUSAL_FEATURE_COLS.
    keep_cols = list(dict.fromkeys([
        "SnapshotDate",
        "Model",
        "API ID",
        TARGET_ENERGY_COL,
        "Mean Min Energy (Wh)",
        "Mean Max Energy (Wh)",
        "First AnswerToken (s)",
        "MedianTokens/s",
        "Artificial Analysis Intelligence Index",
        "CIF",
        "WUE (Site)",
        "WUE (Source)",
        "PUE",
        *FULL_CAUSAL_FEATURE_COLS,
    ]))
    out_df = feat_df[keep_cols].copy()
    out_df.to_parquet(features_path, index=False)

    train_df, val_df, test_df, bounds = make_chronological_splits(out_df)

    manifest = {
        "input_rows": int(len(clean_df)),
        "output_rows": int(len(out_df)),
        "dropped_missing_target_rows": int(len(clean_df) - len(out_df)),
        "target_col": TARGET_ENERGY_COL,
        "static_feature_count": len(STATIC_FEATURE_COLS),
        "full_causal_feature_count": len(FULL_CAUSAL_FEATURE_COLS),
        "categorical_features": list(CATEGORICAL_METADATA_FEATURES),
        "numeric_metadata_features": list(NUMERIC_METADATA_FEATURES),
        "engineered_static_features": list(ENGINEERED_STATIC_NUMERIC_FEATURES),
        "causal_lag_features": list(CAUSAL_LAG_FEATURES),
        "forbidden_leakage_columns_excluded": len(FORBIDDEN_SAME_ROW_LEAKAGE_COLS),
        "chronological_splits": {
            "train": {"start": str(bounds.train_start.date()), "end": str(bounds.train_end.date()), "rows": len(train_df)},
            "val": {"start": str(bounds.val_start.date()), "end": str(bounds.val_end.date()), "rows": len(val_df)},
            "test": {"start": str(bounds.test_start.date()), "end": str(bounds.test_end.date()), "rows": len(test_df)},
        },
        "cold_start_rows_without_prior_obs": int((out_df["has_prior_obs_model_len"] == 0).sum()),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved ML feature table: {features_path} ({out_df.shape})")
    print(f"Saved feature manifest: {manifest_path}")
    return features_path


if __name__ == "__main__":
    run_phase2()
