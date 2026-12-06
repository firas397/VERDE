"""Documented feature, target, and leakage-exclusion configuration for Phase 2."""

from __future__ import annotations

TARGET_ENERGY_COL = "Mean Combined Energy (Wh)"
TARGET_LATENCY_COL = "First AnswerToken (s)"

DATE_COL = "SnapshotDate"
GROUP_KEY_COLS: tuple[str, ...] = ("SnapshotDate", "Model", "length")

# Columns known at request/decision time from metadata (no historical lookback)
CATEGORICAL_METADATA_FEATURES: tuple[str, ...] = (
    "Model",
    "API ID",
    "Company",
    "Size",
    "Hardware",
    "Host",
    "length",
)

NUMERIC_METADATA_FEATURES: tuple[str, ...] = (
    "Query Length",
    "ContextWindow",
)

# Deterministic features derived from metadata columns only
ENGINEERED_STATIC_NUMERIC_FEATURES: tuple[str, ...] = (
    "size_ordinal",
    "length_ordinal",
    "log_query_length",
    "log_context_window",
    "query_to_context_ratio",
    "reasoning_effort_ordinal",
    "is_reasoning_family",
    "is_latency_optimized",
    "snapshot_dayofweek",
    "snapshot_month",
)

# Strictly causal lag features computed ONLY from snapshots strictly prior (< SnapshotDate)
CAUSAL_LAG_FEATURES: tuple[str, ...] = (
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
)

STATIC_FEATURE_COLS: tuple[str, ...] = (
    CATEGORICAL_METADATA_FEATURES
    + NUMERIC_METADATA_FEATURES
    + ENGINEERED_STATIC_NUMERIC_FEATURES
)

FULL_CAUSAL_FEATURE_COLS: tuple[str, ...] = STATIC_FEATURE_COLS + CAUSAL_LAG_FEATURES

# Explicit leakage / forbidden columns that must NEVER appear in X
FORBIDDEN_SAME_ROW_LEAKAGE_COLS: tuple[str, ...] = (
    # Target & variants
    "Mean Combined Energy (Wh)",
    "Mean Min Energy (Wh)",
    "Mean Max Energy (Wh)",
    "Std Combined Energy (Wh)",
    "Std Min Energy (Wh)",
    "Std Max Energy (Wh)",
    # Deterministic Carbon & Water transforms
    "Mean Combined Carbon (gCO2e)",
    "Mean Min Carbon (gCO2e)",
    "Mean Max Carbon (gCO2e)",
    "Std Combined Carbon (gCO2e)",
    "Std Min Carbon (gCO2e)",
    "Std Max Carbon (gCO2e)",
    "Mean Combined Water (Site & Source, mL)",
    "Mean Combined Water (Site, mL)",
    "Mean Combined Water (Source, mL)",
    "Mean Max Water (Site & Source, mL)",
    "Mean Max Water (Site, mL)",
    "Mean Max Water (Source, mL)",
    "Mean Min Water (Site & Source, mL)",
    "Mean Min Water (Site, mL)",
    "Mean Min Water (Source, mL)",
    "Std Combined Water (Site & Source, mL)",
    "Std Combined Water (Site, mL)",
    "Std Combined Water (Source, mL)",
    "Std Max Water (Site & Source, mL)",
    "Std Max Water (Site, mL)",
    "Std Max Water (Source, mL)",
    "Std Min Water (Site & Source, mL)",
    "Std Min Water (Site, mL)",
    "Std Min Water (Source, mL)",
    # Same-row power/utilization/duration columns that reconstruct Energy
    "GPUs Power Draw",
    "Non-GPUs Power Draw",
    "Max GPU Power Utilization",
    "Min GPU Power Utilization",
    "Non-GPU Power Utilization",
    "First AnswerToken (s)",
    "MedianFirst Chunk (s)",
    "P5First Chunk (s)",
    "P25First Chunk (s)",
    "P75First Chunk (s)",
    "P95First Chunk (s)",
    "MedianTokens/s",
    "P5Tokens/s",
    "P25Tokens/s",
    "P75Tokens/s",
    "P95Tokens/s",
)

SIZE_ORDINAL_MAP: dict[str, int] = {
    "Nano": 1,
    "Micro": 2,
    "Small": 3,
    "Medium": 4,
    "Large": 5,
}

LENGTH_ORDINAL_MAP: dict[str, int] = {
    "Short": 1,
    "Medium": 2,
    "Long": 3,
    "Extra Long": 4,
}
