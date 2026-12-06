"""Candidate catalog builder joining ML features with quality benchmarks and infra factors."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.schema import NUMERIC_QUALITY_COLS, PERCENTAGE_QUALITY_COLS, SIGNED_SCORE_QUALITY_COLS

ALL_QUALITY_COLS: tuple[str, ...] = (
    PERCENTAGE_QUALITY_COLS + NUMERIC_QUALITY_COLS + SIGNED_SCORE_QUALITY_COLS
)

# High-coverage benchmark preference order per task domain
DOMAIN_BENCHMARK_PRIORITY: dict[str, tuple[str, ...]] = {
    "coding": (
        "LiveCodeBench (Coding)",
        "SciCode (Coding)",
        "Terminal-Bench Hard (Agentic Coding & Terminal Use)",
        "Artificial Analysis Intelligence Index",
    ),
    "math": (
        "AIME 2025 (Competition Math)",
        "GPQA Diamond (Scientific Reasoning)",
        "Artificial Analysis Intelligence Index",
    ),
    "science": (
        "GPQA Diamond (Scientific Reasoning)",
        "CritPt (Physics Reasoning)",
        "Artificial Analysis Intelligence Index",
    ),
    "summarization": (
        "AA-LCR (Long Context Reasoning)",
        "IFBench (Instruction Following)",
        "Artificial Analysis Intelligence Index",
    ),
    "writing": (
        "IFBench (Instruction Following)",
        "Artificial Analysis Intelligence Index",
        "GPQA Diamond (Scientific Reasoning)",
    ),
    "reasoning": (
        "Humanity's Last Exam (Reasoning & Knowledge)",
        "GPQA Diamond (Scientific Reasoning)",
        "Artificial Analysis Intelligence Index",
    ),
    "general": (
        "Artificial Analysis Intelligence Index",
        "GPQA Diamond (Scientific Reasoning)",
        "IFBench (Instruction Following)",
    ),
}


def infer_length_bucket(prompt_text: str) -> tuple[str, int]:
    """Map raw prompt text length to the dataset's discrete length buckets."""
    approx_tokens = max(1, int(round(len(prompt_text.split()) * 1.35)))
    if approx_tokens <= 450:
        return "Short", 300
    if approx_tokens <= 1200:
        return "Medium", 1000
    if approx_tokens <= 1750:
        return "Long", 1500
    return "Extra Long", 2000


def load_candidate_snapshot(
    project_root: Path | None = None,
    length_bucket: str = "Short",
    as_of_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Return latest known observation per active (Model, length) up to as_of_date."""
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    cache_key = (str(root), length_bucket, str(as_of_date) if as_of_date is not None else "")
    cached = _SNAPSHOT_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    feat_df = pd.read_parquet(root / "data" / "processed" / "features_energy.parquet")
    clean_df = pd.read_parquet(root / "data" / "processed" / "environmental_clean.parquet")

    feat_df["SnapshotDate"] = pd.to_datetime(feat_df["SnapshotDate"])
    clean_df["SnapshotDate"] = pd.to_datetime(clean_df["SnapshotDate"])

    if as_of_date is not None:
        cutoff = pd.to_datetime(as_of_date)
        feat_df = feat_df[feat_df["SnapshotDate"] <= cutoff]
        clean_df = clean_df[clean_df["SnapshotDate"] <= cutoff]

    feat_len = feat_df[feat_df["length"] == length_bucket].copy()
    if feat_len.empty:
        _SNAPSHOT_CACHE[cache_key] = feat_len
        return feat_len.copy()

    # Keep API variants separate when the source reports them independently.
    latest_date = feat_len["SnapshotDate"].max()
    recent_cutoff = latest_date - pd.Timedelta(days=14)
    active = feat_len[feat_len["SnapshotDate"] >= recent_cutoff].sort_values(
        ["SnapshotDate", "Mean Combined Energy (Wh)"]
    )
    latest_feats = active.drop_duplicates(["Model", "API ID"], keep="last")

    # Attach latest available non-null quality benchmarks from clean_df
    q_cols = [c for c in ALL_QUALITY_COLS if c in clean_df.columns]
    clean_sub = clean_df[clean_df["length"] == length_bucket].sort_values("SnapshotDate")
    latest_quality = clean_sub.groupby(["Model", "API ID"], as_index=False)[q_cols].last()

    merged = latest_feats.merge(
        latest_quality,
        on=["Model", "API ID"],
        how="left",
        suffixes=("", "_q"),
    ).reset_index(drop=True)
    _SNAPSHOT_CACHE[cache_key] = merged
    return merged.copy()


_SNAPSHOT_CACHE: dict[tuple[str, str, str], pd.DataFrame] = {}
