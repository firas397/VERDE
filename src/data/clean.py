"""Deterministic Phase 1 cleaning pipeline for master_environmental_dataset.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import (
    EXCLUDED_COLUMNS,
    PERCENTAGE_QUALITY_COLS,
    SIGNED_SCORE_QUALITY_COLS,
    TOKENS_PER_SEC_COLS,
)

UNICODE_MINUS = "\u2212"
MISSING_TOKENS = {"", "--", "nan", "NaN", "None"}


def load_raw_dataset(raw_path: Path | str) -> pd.DataFrame:
    """Load the immutable raw CSV without mutating it."""
    return pd.read_csv(raw_path, low_memory=False)


def _parse_context_window(series: pd.Series) -> tuple[pd.Series, int]:
    """Convert strings like '400k' or '1m' into integer token counts."""
    s = series.astype(str).str.strip().str.lower()
    multipliers = np.where(s.str.endswith("m"), 1_000_000, np.where(s.str.endswith("k"), 1_000, 1))
    digits = s.str.rstrip("km")
    parsed = pd.to_numeric(digits, errors="raise") * multipliers
    return parsed.astype("int64"), int(len(s))


def _clean_percentage_series(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Strip '%' only on explicit percentage columns and map '--'/blanks to NaN."""
    raw_str = series.where(series.notna(), np.nan)
    non_null = raw_str.dropna().astype(str).str.strip()
    pct_count = int(non_null.str.endswith("%").sum())
    dash_count = int((non_null == "--").sum())
    uminus_count = int(non_null.str.contains(UNICODE_MINUS, regex=False).sum())

    cleaned = (
        non_null.replace(list(MISSING_TOKENS), np.nan)
        .dropna()
        .str.replace(UNICODE_MINUS, "-", regex=False)
        .str.rstrip("%")
        .str.strip()
    )
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out.loc[cleaned.index] = pd.to_numeric(cleaned, errors="raise").astype("float64")
    return out, {
        "pct_stripped": pct_count,
        "dash_to_nan": dash_count,
        "uminus_replaced": uminus_count,
    }


def _clean_signed_numeric_series(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Clean numeric text columns containing Unicode minus and '--'."""
    non_null = series.dropna().astype(str).str.strip()
    dash_count = int((non_null == "--").sum())
    uminus_count = int(non_null.str.contains(UNICODE_MINUS, regex=False).sum())

    cleaned = (
        non_null.replace(list(MISSING_TOKENS), np.nan)
        .dropna()
        .str.replace(UNICODE_MINUS, "-", regex=False)
        .str.strip()
    )
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out.loc[cleaned.index] = pd.to_numeric(cleaned, errors="raise").astype("float64")
    return out, {"dash_to_nan": dash_count, "uminus_replaced": uminus_count}


def _clean_comma_numeric_series(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Clean numeric text columns containing thousands-separator commas."""
    non_null = series.dropna().astype(str).str.strip()
    comma_count = int(non_null.str.contains(",", regex=False).sum())
    dash_count = int((non_null == "--").sum())

    cleaned = (
        non_null.replace(list(MISSING_TOKENS), np.nan)
        .dropna()
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    out = pd.Series(np.nan, index=series.index, dtype="float64")
    out.loc[cleaned.index] = pd.to_numeric(cleaned, errors="raise").astype("float64")
    return out, {"commas_stripped": comma_count, "dash_to_nan": dash_count}


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply deterministic Phase 1 cleaning without mutating the input DataFrame."""
    df = raw_df.copy()
    corrections: dict[str, Any] = {
        "input_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
        "dropped_columns": [],
        "percentage_columns": {},
        "signed_numeric_columns": {},
        "comma_numeric_columns": {},
        "context_window_parsed_rows": 0,
        "snapshot_date_parsed_rows": 0,
    }

    # 1. Explicit SnapshotDate parsing (MM/DD/YYYY observed in audit)
    df["SnapshotDate"] = pd.to_datetime(
        df["SnapshotDate"].astype(str).str.strip(),
        format="%m/%d/%Y",
        errors="raise",
    )
    corrections["snapshot_date_parsed_rows"] = int(df["SnapshotDate"].notna().sum())

    # 2. ContextWindow (e.g., 400k, 1m -> tokens)
    df["ContextWindow"], parsed_cw = _parse_context_window(df["ContextWindow"])
    corrections["context_window_parsed_rows"] = parsed_cw

    # 3. Percentage quality columns
    for col in PERCENTAGE_QUALITY_COLS:
        if col in df.columns:
            df[col], stats = _clean_percentage_series(df[col])
            corrections["percentage_columns"][col] = stats

    # 4. Signed score columns with Unicode minus
    for col in SIGNED_SCORE_QUALITY_COLS:
        if col in df.columns:
            df[col], stats = _clean_signed_numeric_series(df[col])
            corrections["signed_numeric_columns"][col] = stats

    # 5. Throughput columns with thousands commas
    for col in TOKENS_PER_SEC_COLS:
        if col in df.columns:
            df[col], stats = _clean_comma_numeric_series(df[col])
            corrections["comma_numeric_columns"][col] = stats

    # 6. Exclude completely empty columns documented by audit
    for col in EXCLUDED_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])
            corrections["dropped_columns"].append(col)

    # 7. Strip whitespace on remaining categorical string columns
    for col in ("Model", "API ID", "Company", "Size", "Hardware", "Host", "length"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    corrections["output_shape"] = [int(df.shape[0]), int(df.shape[1])]
    return df, corrections
