"""Phase 1 dataset audit, data dictionary, missingness, duplicate, and physics checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import DUPLICATE_KEY_COLS, classify_column


def build_data_dictionary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    """Create the exact 109-column data dictionary comparing raw vs cleaned states."""
    rows = []
    n_rows = len(raw_df)
    for idx, col in enumerate(raw_df.columns, start=1):
        spec = classify_column(col)
        raw_missing = int(raw_df[col].isna().sum())
        if col in clean_df.columns:
            clean_dtype = str(clean_df[col].dtype)
            clean_missing = int(clean_df[col].isna().sum())
            available_in_clean = True
        else:
            clean_dtype = "excluded"
            clean_missing = n_rows
            available_in_clean = False

        rows.append({
            "column_index": idx,
            "column_name": col,
            "family": spec.family,
            "initial_dtype": str(raw_df[col].dtype),
            "final_dtype": clean_dtype,
            "unit": spec.unit,
            "definition": spec.definition,
            "source_type": spec.source_type,
            "available_in_clean": available_in_clean,
            "non_null_raw": n_rows - raw_missing,
            "missing_raw": raw_missing,
            "pct_missing_raw": round(100.0 * raw_missing / n_rows, 4),
            "non_null_clean": n_rows - clean_missing if available_in_clean else 0,
            "missing_clean": clean_missing,
            "pct_missing_clean": round(100.0 * clean_missing / n_rows, 4),
            "recommended_role": spec.recommended_role,
        })
    return pd.DataFrame(rows)


def build_missing_values_report(data_dict_df: pd.DataFrame) -> pd.DataFrame:
    """Return missing value breakdown sorted by clean missingness."""
    cols = [
        "column_name",
        "family",
        "available_in_clean",
        "missing_raw",
        "pct_missing_raw",
        "missing_clean",
        "pct_missing_clean",
        "recommended_role",
    ]
    return data_dict_df[cols].sort_values(
        by=["pct_missing_clean", "column_name"],
        ascending=[False, True],
    ).reset_index(drop=True)


def build_duplicate_audit(clean_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect exact duplicates and (SnapshotDate, Model, length) duplicate groups."""
    exact_dup_count = int(clean_df.duplicated().sum())
    key_cols = list(DUPLICATE_KEY_COLS)
    dup_mask = clean_df.duplicated(subset=key_cols, keep=False)
    dup_df = clean_df.loc[dup_mask].copy()

    if dup_df.empty:
        summary = {
            "exact_duplicate_rows": exact_dup_count,
            "key_duplicate_rows": 0,
            "key_duplicate_groups": 0,
            "policy": "keep_distinct_variants_group_in_splits",
        }
        return dup_df, summary

    dup_df["duplicate_group_id"] = dup_df.groupby(key_cols).ngroup()
    group_stats = dup_df.groupby("duplicate_group_id").agg(
        group_size=("Model", "size"),
        energy_min=("Mean Combined Energy (Wh)", "min"),
        energy_max=("Mean Combined Energy (Wh)", "max"),
        energy_median=("Mean Combined Energy (Wh)", "median"),
        intel_nunique=("Artificial Analysis Intelligence Index", "nunique"),
    )
    group_stats["energy_rel_spread"] = (
        (group_stats["energy_max"] - group_stats["energy_min"])
        / group_stats["energy_median"].replace(0, np.nan)
    )

    audit_cols = [
        "duplicate_group_id",
        "SnapshotDate",
        "Model",
        "API ID",
        "length",
        "Hardware",
        "Host",
        "Artificial Analysis Intelligence Index",
        "IFBench (Instruction Following)",
        "Mean Combined Energy (Wh)",
        "MedianTokens/s",
        "First AnswerToken (s)",
    ]
    available_cols = [c for c in audit_cols if c in dup_df.columns]
    out_df = dup_df[available_cols].merge(
        group_stats[["group_size", "energy_rel_spread", "intel_nunique"]],
        on="duplicate_group_id",
        how="left",
    ).sort_values(["SnapshotDate", "Model", "length", "Mean Combined Energy (Wh)"])
    out_df["documented_rule"] = "keep_distinct_variant_must_group_in_splits"

    summary = {
        "exact_duplicate_rows": exact_dup_count,
        "key_duplicate_rows": int(len(dup_df)),
        "key_duplicate_groups": int(dup_df["duplicate_group_id"].nunique()),
        "models_affected": dup_df["Model"].value_counts().to_dict(),
        "median_energy_rel_spread": float(group_stats["energy_rel_spread"].median()),
        "max_energy_rel_spread": float(group_stats["energy_rel_spread"].max()),
        "policy": "keep_distinct_variants_and_group_by_key_in_temporal_splits",
    }
    return out_df.reset_index(drop=True), summary


def verify_physical_relations(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Verify deterministic physical relations and physical bounds documented in the audit."""
    e = clean_df["Mean Combined Energy (Wh)"]
    c = clean_df["Mean Combined Carbon (gCO2e)"]
    ws = clean_df["Mean Combined Water (Source, mL)"]
    wsite = clean_df["Mean Combined Water (Site, mL)"]
    wss = clean_df["Mean Combined Water (Site & Source, mL)"]

    err_carbon = (c - clean_df["CIF"] * e).abs()
    err_w_source = (ws - clean_df["WUE (Source)"] * e).abs()
    err_w_site = (wsite - (clean_df["WUE (Site)"] * e / clean_df["PUE"])).abs()
    err_w_total = (wss - (wsite + ws)).abs()

    # Bounds check (ignoring known signed Omniscience Index)
    non_negative_violations: dict[str, int] = {}
    for col in clean_df.select_dtypes(include="number").columns:
        if col == "ArtificialAnalysisOmniscience Index":
            continue
        neg = int((clean_df[col] < 0).sum())
        if neg > 0:
            non_negative_violations[col] = neg

    return {
        "carbon_eq_cif_times_energy_max_abs_err": float(err_carbon.max()),
        "water_source_eq_wue_source_times_energy_max_abs_err": float(err_w_source.max()),
        "water_site_eq_wue_site_times_energy_div_pue_max_abs_err": float(err_w_site.max()),
        "water_total_eq_site_plus_source_max_abs_err": float(err_w_total.max()),
        "non_negative_violations": non_negative_violations,
        "missing_energy_rows": int(e.isna().sum()),
    }


def write_audit_reports(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    corrections: dict[str, Any],
    reports_dir: Path,
) -> dict[str, Any]:
    """Generate and save all Phase 1 audit reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    data_dict = build_data_dictionary(raw_df, clean_df)
    missing_df = build_missing_values_report(data_dict)
    dup_df, dup_summary = build_duplicate_audit(clean_df)
    physics = verify_physical_relations(clean_df)

    data_dict.to_csv(reports_dir / "data_dictionary.csv", index=False)
    missing_df.to_csv(reports_dir / "missing_values.csv", index=False)
    dup_df.to_csv(reports_dir / "duplicate_audit.csv", index=False)

    quality_checks = {
        "raw_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
        "clean_shape": [int(clean_df.shape[0]), int(clean_df.shape[1])],
        "snapshot_date_min": str(clean_df["SnapshotDate"].min().date()),
        "snapshot_date_max": str(clean_df["SnapshotDate"].max().date()),
        "snapshot_count": int(clean_df["SnapshotDate"].nunique()),
        "unique_models": int(clean_df["Model"].nunique()),
        "unique_api_ids": int(clean_df["API ID"].nunique()),
        "unique_companies": int(clean_df["Company"].nunique()),
        "unique_hosts": int(clean_df["Host"].nunique()),
        "cleaning_corrections": corrections,
        "duplicate_audit": dup_summary,
        "physical_verification": physics,
    }
    with (reports_dir / "quality_checks.json").open("w", encoding="utf-8") as fh:
        json.dump(quality_checks, fh, indent=2)

    return quality_checks
