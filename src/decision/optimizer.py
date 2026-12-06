"""Deterministic, explainable Decision Engine (Phase 5)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.decision.catalog import infer_length_bucket, load_candidate_snapshot
from src.decision.constraints import UserPreferences, evaluate_constraints
from src.decision.profile import PromptProfile, effective_selection_values
from src.models.impact_calculator import (
    PROVENANCE_CARBON,
    PROVENANCE_WATER_COMBINED,
    PROVENANCE_WATER_SITE,
    PROVENANCE_WATER_SOURCE,
    compute_impacts_dataframe,
)


@dataclass(frozen=True)
class DecisionResult:
    status: str  # "RECOMMENDED" | "NO_FEASIBLE_CANDIDATE"
    prompt_length_bucket: str
    query_length_tokens: int
    domain: str
    profile_confidence: float | None
    expected_output_length_bucket: str
    primary_benchmark: str | None
    quality_threshold_tau: float
    risk_tolerance: str
    recommended_model: str | None
    recommended_api_id: str | None
    recommended_company: str | None
    recommended_host: str | None
    recommended_snapshot_date: str | None
    explanation: str
    relaxation_advice: list[str]
    candidates: pd.DataFrame


def compute_pareto_frontier(feasible_df: pd.DataFrame) -> pd.Series:
    """Flag Pareto-optimal feasible candidates minimizing (Energy, Latency) and maximizing Quality."""
    if feasible_df.empty:
        return pd.Series(dtype=bool, index=feasible_df.index)

    e = feasible_df["decision_energy_wh"].to_numpy(dtype=float)
    l = feasible_df["decision_latency_s"].to_numpy(dtype=float)
    q = feasible_df["quality_score"].to_numpy(dtype=float)

    is_pareto = np.ones(len(feasible_df), dtype=bool)
    for i in range(len(feasible_df)):
        for j in range(len(feasible_df)):
            if i == j:
                continue
            dominates = (
                (e[j] <= e[i])
                and (l[j] <= l[i])
                and (q[j] >= q[i])
                and ((e[j] < e[i]) or (l[j] < l[i]) or (q[j] > q[i]))
            )
            if dominates:
                is_pareto[i] = False
                break
    return pd.Series(is_pareto, index=feasible_df.index)


def _summarize_rejections(evaluated: pd.DataFrame) -> list[str]:
    """Generate actionable relaxation hints when zero candidates are feasible."""
    counts: dict[str, int] = {}
    for reasons in evaluated["rejection_reasons"]:
        for r in reasons:
            key = r.split(" (")[0]
            counts[key] = counts.get(key, 0) + 1
    if not counts:
        return ["No active candidates found for the selected snapshot or length bucket."]
    ordered = sorted(counts.items(), key=lambda x: -x[1])
    return [f"{k}: rejected {v}/{len(evaluated)} candidates" for k, v in ordered]


def score_and_select(
    prompt_text: str,
    prefs: UserPreferences,
    profile: PromptProfile | None = None,
    project_root: Path | None = None,
    as_of_date: pd.Timestamp | str | None = None,
) -> DecisionResult:
    """Select from snapshot measurements using hard constraints and deterministic impacts."""
    root = project_root or Path(__file__).resolve().parents[2]
    inferred_bucket, query_len = infer_length_bucket(prompt_text)
    length_bucket = profile.length_bucket if profile is not None else inferred_bucket
    if profile is not None:
        expected_domain, expected_reasoning = effective_selection_values(profile)
        if prefs.domain != expected_domain or prefs.reasoning_level != expected_reasoning:
            raise ValueError(
                "UserPreferences domain and reasoning_level must match the effective PromptProfile."
            )

    catalog = load_candidate_snapshot(root, length_bucket=length_bucket, as_of_date=as_of_date)
    if catalog.empty:
        return DecisionResult(
            status="NO_FEASIBLE_CANDIDATE",
            prompt_length_bucket=length_bucket,
            query_length_tokens=query_len,
            domain=prefs.domain,
            profile_confidence=profile.confidence if profile is not None else None,
            expected_output_length_bucket=(
                profile.expected_output_length_bucket if profile is not None else "uncertain"
            ),
            primary_benchmark=None,
            quality_threshold_tau=0.0,
            risk_tolerance=prefs.risk_tolerance,
            recommended_model=None,
            recommended_api_id=None,
            recommended_company=None,
            recommended_host=None,
            recommended_snapshot_date=None,
            explanation="No candidates available for this length bucket.",
            relaxation_advice=["Check catalog snapshot availability."],
            candidates=catalog,
        )

    # Use values observed in the candidate's latest source snapshot, not an ML nowcast.
    e_pred = catalog["Mean Combined Energy (Wh)"].to_numpy(dtype=float)
    e_lo = catalog["Mean Min Energy (Wh)"].to_numpy(dtype=float)
    e_hi = catalog["Mean Max Energy (Wh)"].to_numpy(dtype=float)
    l_pred = catalog["First AnswerToken (s)"].to_numpy(dtype=float)
    l_lo = l_pred.copy()
    l_hi = l_pred.copy()

    # Derive deterministic Carbon and separate Site/Source Water.
    impacts = compute_impacts_dataframe(catalog, e_pred, e_lo, e_hi)

    scored = catalog.copy()
    for col in impacts.columns:
        scored[col] = impacts[col]
    scored["pred_latency_s"] = l_pred
    scored["pred_latency_low_s"] = l_lo
    scored["pred_latency_high_s"] = l_hi
    scored["provenance_energy"] = "snapshot_derived_estimate"
    scored["provenance_latency"] = "measured_at_snapshot"
    scored["provenance_quality"] = "measured_benchmark"

    # 4. Apply hard user constraints (no arbitrary weighted sum)
    evaluated, meta = evaluate_constraints(scored, prefs)

    feasible = evaluated[evaluated["feasible"]].copy()
    evaluated["pareto_optimal"] = False

    if feasible.empty:
        advice = _summarize_rejections(evaluated)
        return DecisionResult(
            status="NO_FEASIBLE_CANDIDATE",
            prompt_length_bucket=length_bucket,
            query_length_tokens=query_len,
            domain=prefs.domain,
            profile_confidence=profile.confidence if profile is not None else None,
            expected_output_length_bucket=(
                profile.expected_output_length_bucket if profile is not None else "uncertain"
            ),
            primary_benchmark=meta["primary_benchmark"],  # type: ignore[arg-type]
            quality_threshold_tau=float(meta["quality_threshold_tau"] or 0.0),
            risk_tolerance=prefs.risk_tolerance,
            recommended_model=None,
            recommended_api_id=None,
            recommended_company=None,
            recommended_host=None,
            recommended_snapshot_date=None,
            explanation="No candidate satisfied all constraints; refusing silent fallback.",
            relaxation_advice=advice,
            candidates=evaluated.sort_values(["feasible", "decision_energy_wh"], ascending=[False, True]).reset_index(drop=True),
        )

    pareto_flags = compute_pareto_frontier(feasible)
    evaluated.loc[pareto_flags.index, "pareto_optimal"] = pareto_flags

    # Select argmin_m U_E(m) (or E_hat in standard mode), tie-break by lower latency then higher quality
    ranked_feasible = feasible.sort_values(
        by=["decision_energy_wh", "decision_latency_s", "quality_score"],
        ascending=[True, True, False],
    )
    winner = ranked_feasible.iloc[0]

    # Sort all evaluated candidates cleanly for display
    ordered = evaluated.sort_values(
        by=["feasible", "decision_energy_wh", "decision_latency_s"],
        ascending=[False, True, True],
    ).reset_index(drop=True)

    n_total = len(evaluated)
    n_feasible = len(feasible)
    explanation = (
        f"Selected {winner['Model']} ({winner['Company']} via {winner['Host']}) out of {n_total} candidates "
        f"({n_feasible} feasible). Passed {meta['primary_benchmark']} >= {meta['quality_threshold_tau']:.2f} "
        f"(score {winner['quality_score']:.2f}, measured_benchmark) and achieved lowest {prefs.risk_tolerance} "
        f"energy {winner['decision_energy_wh']:.3f} Wh (snapshot-derived estimate at "
        f"{pd.to_datetime(winner['SnapshotDate']).date()}, range "
        f"[{winner['pred_energy_low_wh']:.3f}, {winner['pred_energy_high_wh']:.3f}] Wh), "
        f"TTFT {winner['pred_latency_s']:.2f} s (measured at snapshot "
        f"{pd.to_datetime(winner['SnapshotDate']).date()}), "
        f"Carbon {winner['pred_carbon_gco2e']:.3f} gCO2e ({PROVENANCE_CARBON}), "
        f"Water Site {winner['pred_water_site_ml']:.3f} mL ({PROVENANCE_WATER_SITE}), "
        f"Water Source {winner['pred_water_source_ml']:.3f} mL ({PROVENANCE_WATER_SOURCE}), "
        f"Combined Water {winner['pred_water_total_ml']:.3f} mL ({PROVENANCE_WATER_COMBINED})."
    )

    return DecisionResult(
        status="RECOMMENDED",
        prompt_length_bucket=length_bucket,
        query_length_tokens=query_len,
        domain=prefs.domain,
        profile_confidence=profile.confidence if profile is not None else None,
        expected_output_length_bucket=(
            profile.expected_output_length_bucket if profile is not None else "uncertain"
        ),
        primary_benchmark=meta["primary_benchmark"],  # type: ignore[arg-type]
        quality_threshold_tau=float(meta["quality_threshold_tau"] or 0.0),
        risk_tolerance=prefs.risk_tolerance,
        recommended_model=str(winner["Model"]),
        recommended_api_id=str(winner["API ID"]),
        recommended_company=str(winner["Company"]),
        recommended_host=str(winner["Host"]),
        recommended_snapshot_date=str(pd.to_datetime(winner["SnapshotDate"]).date()),
        explanation=explanation,
        relaxation_advice=[],
        candidates=ordered,
    )
