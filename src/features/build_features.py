"""Leakage-free feature engineering for GreenProof AI / VERDE."""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

from src.features.config import (
    DATE_COL,
    FORBIDDEN_SAME_ROW_LEAKAGE_COLS,
    FULL_CAUSAL_FEATURE_COLS,
    LENGTH_ORDINAL_MAP,
    SIZE_ORDINAL_MAP,
    TARGET_ENERGY_COL,
)


def _extract_reasoning_effort(model_name: str) -> int:
    """Map explicit effort tags in model name to ordinal 0..4."""
    lower = model_name.lower()
    if "(high)" in lower:
        return 4
    if "(medium)" in lower:
        return 3
    if "(low)" in lower:
        return 2
    if "(minimal)" in lower:
        return 1
    return 0


def _is_reasoning_family(model_name: str) -> int:
    """Identify reasoning-capable model families from model name only."""
    lower = model_name.lower()
    if any(tok in lower for tok in ("thinking", "reasoning", "gpt-5", " r1")):
        return 1
    if re.search(r"\bo[134](?:\b|-)", lower):
        return 1
    return 0


def _is_latency_optimized(model_name: str) -> int:
    """Identify speed/latency-optimized variants from model name only."""
    lower = model_name.lower()
    return int("fast" in lower or "latency optimized" in lower)


def add_static_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic decision-time features derived purely from metadata."""
    out = df.copy()
    out["size_ordinal"] = out["Size"].map(SIZE_ORDINAL_MAP).astype("int64")
    out["length_ordinal"] = out["length"].map(LENGTH_ORDINAL_MAP).astype("int64")
    out["log_query_length"] = np.log1p(out["Query Length"].astype("float64"))
    out["log_context_window"] = np.log1p(out["ContextWindow"].astype("float64"))
    out["query_to_context_ratio"] = (
        out["Query Length"].astype("float64") / out["ContextWindow"].astype("float64")
    )
    out["reasoning_effort_ordinal"] = out["Model"].map(_extract_reasoning_effort).astype("int64")
    out["is_reasoning_family"] = out["Model"].map(_is_reasoning_family).astype("int64")
    out["is_latency_optimized"] = out["Model"].map(_is_latency_optimized).astype("int64")

    dt = pd.to_datetime(out[DATE_COL])
    out["snapshot_dayofweek"] = dt.dt.dayofweek.astype("int64")
    out["snapshot_month"] = dt.dt.month.astype("int64")
    return out


def add_causal_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past (< SnapshotDate) lag features per (Model, length).

    Aggregating by (SnapshotDate, Model, length) first ensures that multiple
    variants on the same date (e.g. DeepSeek duplicate-key rows) never leak
    same-day information into each other, and shift(1) guarantees only dates
    strictly earlier than SnapshotDate are used.
    """
    out = df.copy()
    out[DATE_COL] = pd.to_datetime(out[DATE_COL])

    daily = (
        out.groupby([DATE_COL, "Model", "length"], as_index=False)
        .agg(
            _day_energy=(TARGET_ENERGY_COL, "mean"),
            _day_ttft=("First AnswerToken (s)", "mean"),
            _day_tps=("MedianTokens/s", "mean"),
            _day_intel=("Artificial Analysis Intelligence Index", "mean"),
        )
        .sort_values(["Model", "length", DATE_COL])
        .reset_index(drop=True)
    )

    grp = daily.groupby(["Model", "length"], sort=False)

    daily["prior_obs_count_model_len"] = grp.cumcount().astype("int64")
    daily["has_prior_obs_model_len"] = (daily["prior_obs_count_model_len"] > 0).astype("int64")

    prev_date = grp[DATE_COL].shift(1)
    daily["days_since_last_obs_model_len"] = (
        (daily[DATE_COL] - prev_date).dt.days.astype("float64")
    )

    daily["last_energy_model_len"] = grp["_day_energy"].shift(1)
    daily["expanding_mean_energy_model_len"] = (
        grp["_day_energy"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    daily["rolling5_mean_energy_model_len"] = (
        grp["_day_energy"]
        .transform(lambda s: s.shift(1).rolling(window=5, min_periods=1).mean())
    )
    daily["last_ttft_model_len"] = grp["_day_ttft"].shift(1)
    daily["expanding_mean_ttft_model_len"] = (
        grp["_day_ttft"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    )
    daily["rolling5_mean_ttft_model_len"] = (
        grp["_day_ttft"]
        .transform(lambda s: s.shift(1).rolling(window=5, min_periods=1).mean())
    )
    daily["last_tps_model_len"] = grp["_day_tps"].shift(1)
    daily["last_intel_index_model_len"] = grp["_day_intel"].shift(1)

    lag_cols = [
        "has_prior_obs_model_len",
        "prior_obs_count_model_len",
        "days_since_last_obs_model_len",
        "last_energy_model_len",
        "expanding_mean_energy_model_len",
        "rolling5_mean_energy_model_len",
        "last_ttft_model_len",
        "expanding_mean_ttft_model_len",
        "rolling5_mean_ttft_model_len",
        "last_tps_model_len",
        "last_intel_index_model_len",
    ]
    join_df = daily[[DATE_COL, "Model", "length", *lag_cols]]
    return out.merge(join_df, on=[DATE_COL, "Model", "length"], how="left", validate="many_to_one")


def assert_no_leakage(feature_cols: Iterable[str]) -> None:
    """Fail fast if any forbidden same-row leakage or projection column is selected."""
    cols = set(feature_cols)
    forbidden = cols.intersection(FORBIDDEN_SAME_ROW_LEAKAGE_COLS)
    if forbidden:
        raise ValueError(f"Forbidden leakage features detected: {sorted(forbidden)}")
    projections = [c for c in cols if "Prompts (" in c]
    if projections:
        raise ValueError(f"Projection columns cannot be ML features: {sorted(projections)}")


def build_feature_table(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Filter valid target rows and construct static + strictly causal features."""
    valid = clean_df.dropna(subset=[TARGET_ENERGY_COL]).copy()
    valid = add_static_features(valid)
    valid = add_causal_lag_features(valid)
    assert_no_leakage(FULL_CAUSAL_FEATURE_COLS)
    return valid.sort_values([DATE_COL, "Model", "length"]).reset_index(drop=True)
