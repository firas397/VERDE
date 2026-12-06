"""Deterministic user constraint definitions and feasibility filtering (Phase 5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.decision.catalog import DOMAIN_BENCHMARK_PRIORITY

REASONING_MIN_EFFORT: dict[str, int] = {
    "any": 0,
    "low": 0,
    "medium": 2,
    "high": 3,
}


@dataclass(frozen=True)
class UserPreferences:
    domain: str = "general"
    min_quality_ratio: float = 0.85
    min_quality_abs: Optional[float] = None
    max_latency_s: Optional[float] = None
    reasoning_level: str = "any"
    max_energy_wh: Optional[float] = None
    max_carbon_gco2e: Optional[float] = None
    max_water_site_ml: Optional[float] = None
    max_water_source_ml: Optional[float] = None
    allowed_companies: tuple[str, ...] = field(default_factory=tuple)
    allowed_hosts: tuple[str, ...] = field(default_factory=tuple)
    risk_tolerance: str = "prudent"  # "prudent" (upper conformal bound) | "standard" (point pred)

    def __post_init__(self) -> None:
        if self.risk_tolerance not in ("prudent", "standard"):
            raise ValueError(f"risk_tolerance must be 'prudent' or 'standard', got {self.risk_tolerance!r}")
        if self.reasoning_level not in REASONING_MIN_EFFORT:
            raise ValueError(f"Unsupported reasoning_level: {self.reasoning_level!r}")


def select_benchmark_for_candidate(row: pd.Series, domain: str) -> tuple[str | None, float | None]:
    """Pick the highest-priority non-null benchmark for the requested domain."""
    priorities = DOMAIN_BENCHMARK_PRIORITY.get(domain, DOMAIN_BENCHMARK_PRIORITY["general"])
    for col in priorities:
        if col in row.index and pd.notna(row[col]):
            return col, float(row[col])
    return None, None


def evaluate_constraints(
    candidates: pd.DataFrame,
    prefs: UserPreferences,
) -> tuple[pd.DataFrame, dict[str, float | str | None]]:
    """Evaluate every candidate against user constraints without arbitrary weights."""
    df = candidates.copy()
    prudent = prefs.risk_tolerance == "prudent"

    energy_col = "pred_energy_high_wh" if prudent else "pred_energy_wh"
    latency_col = "pred_latency_high_s" if prudent else "pred_latency_s"
    carbon_col = "pred_carbon_high_gco2e" if prudent else "pred_carbon_gco2e"
    w_site_col = "pred_water_site_high_ml" if prudent else "pred_water_site_ml"
    w_source_col = "pred_water_source_high_ml" if prudent else "pred_water_source_ml"

    # Choose domain primary benchmark if available across candidates; fall back per row if needed
    priorities = DOMAIN_BENCHMARK_PRIORITY.get(prefs.domain, DOMAIN_BENCHMARK_PRIORITY["general"])
    primary_bench = next((c for c in priorities if c in df.columns and df[c].notna().any()), None)

    bench_names: list[str | None] = []
    bench_scores: list[float] = []
    for _, row in df.iterrows():
        if primary_bench is not None and pd.notna(row.get(primary_bench)):
            bench_names.append(primary_bench)
            bench_scores.append(float(row[primary_bench]))
        else:
            b_name, b_val = select_benchmark_for_candidate(row, prefs.domain)
            bench_names.append(b_name)
            bench_scores.append(float(b_val) if b_val is not None else np.nan)

    df["quality_benchmark_used"] = bench_names
    df["quality_score"] = bench_scores

    # Compute threshold tau_k on the primary benchmark (never mix incompatible scales blindly)
    if prefs.min_quality_abs is not None:
        tau_k = float(prefs.min_quality_abs)
    elif primary_bench is not None:
        valid_primary = df.loc[df["quality_benchmark_used"] == primary_bench, "quality_score"].dropna()
        max_primary = float(valid_primary.max()) if not valid_primary.empty else 0.0
        tau_k = prefs.min_quality_ratio * max_primary
    else:
        tau_k = 0.0

    min_effort = REASONING_MIN_EFFORT[prefs.reasoning_level]
    required_measurements = {
        "snapshot_energy": energy_col,
        "snapshot_latency": latency_col,
        "snapshot_carbon": carbon_col,
        "snapshot_site_water": w_site_col,
        "snapshot_source_water": w_source_col,
    }

    feasible_flags: list[bool] = []
    rejection_reasons: list[list[str]] = []

    for _, row in df.iterrows():
        reasons: list[str] = []
        for label, column in required_measurements.items():
            value = row.get(column)
            if value is None or pd.isna(value) or not np.isfinite(float(value)):
                reasons.append(f"missing_{label}")

        if prefs.allowed_companies and row["Company"] not in prefs.allowed_companies:
            reasons.append(f"company_not_allowed ({row['Company']})")

        if prefs.allowed_hosts and row["Host"] not in prefs.allowed_hosts:
            reasons.append(f"host_not_allowed ({row['Host']})")

        if min_effort > 0:
            effort = int(row.get("reasoning_effort_ordinal", 0))
            is_r = int(row.get("is_reasoning_family", 0))
            if effort < min_effort and not (prefs.reasoning_level == "medium" and is_r == 1):
                reasons.append(f"insufficient_reasoning_capability (effort={effort}, family={is_r})")

        q_val = row["quality_score"]
        if pd.isna(q_val):
            reasons.append("missing_relevant_quality_benchmark")
        elif primary_bench is not None and row["quality_benchmark_used"] != primary_bench:
            reasons.append(f"missing_primary_benchmark ({primary_bench})")
        elif float(q_val) < tau_k:
            reasons.append(f"quality_below_threshold ({q_val:.2f} < {tau_k:.2f})")

        if prefs.max_latency_s is not None and float(row[latency_col]) > prefs.max_latency_s:
            reasons.append(f"latency_exceeds_max ({row[latency_col]:.2f}s > {prefs.max_latency_s:.2f}s)")

        if prefs.max_energy_wh is not None and float(row[energy_col]) > prefs.max_energy_wh:
            reasons.append(f"energy_exceeds_budget ({row[energy_col]:.2f}Wh > {prefs.max_energy_wh:.2f}Wh)")

        if prefs.max_carbon_gco2e is not None and float(row[carbon_col]) > prefs.max_carbon_gco2e:
            reasons.append(f"carbon_exceeds_budget ({row[carbon_col]:.2f}g > {prefs.max_carbon_gco2e:.2f}g)")

        if prefs.max_water_site_ml is not None and float(row[w_site_col]) > prefs.max_water_site_ml:
            reasons.append(f"water_site_exceeds_budget ({row[w_site_col]:.2f}mL > {prefs.max_water_site_ml:.2f}mL)")

        if prefs.max_water_source_ml is not None and float(row[w_source_col]) > prefs.max_water_source_ml:
            reasons.append(f"water_source_exceeds_budget ({row[w_source_col]:.2f}mL > {prefs.max_water_source_ml:.2f}mL)")

        feasible_flags.append(len(reasons) == 0)
        rejection_reasons.append(reasons)

    df["feasible"] = feasible_flags
    df["rejection_reasons"] = rejection_reasons
    df["decision_energy_wh"] = df[energy_col]
    df["decision_latency_s"] = df[latency_col]

    meta = {
        "primary_benchmark": primary_bench,
        "quality_threshold_tau": float(tau_k),
        "risk_tolerance": prefs.risk_tolerance,
    }
    return df, meta
