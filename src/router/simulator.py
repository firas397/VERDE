"""Phase 7 LLM router in deterministic simulation mode with explicit fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from src.decision.constraints import UserPreferences
from src.decision.optimizer import DecisionResult


@dataclass(frozen=True)
class RouterResponse:
    status: str  # "SIMULATED_OK" | "FALLBACK_SIMULATED_OK" | "REFUSED"
    used_model: str | None
    used_api_id: str | None
    originally_recommended_model: str | None
    fallback_triggered: bool
    fallback_reason: str | None
    client_latency_ms: float
    timestamp_utc: str
    response_text: str
    provenance: str


def simulate_route_and_generate(
    prompt: str,
    decision: DecisionResult,
    prefs: UserPreferences,
    unavailable_models: Iterable[str] = (),
    max_tokens: int = 512,
) -> RouterResponse:
    """Simulate LLM routing using DecisionResult with explicit unavailability fallback."""
    t0 = time.perf_counter()
    unavailable = set(unavailable_models)
    ts = datetime.now(timezone.utc).isoformat()

    if decision.status != "RECOMMENDED" or decision.recommended_model is None:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RouterResponse(
            status="REFUSED",
            used_model=None,
            used_api_id=None,
            originally_recommended_model=None,
            fallback_triggered=False,
            fallback_reason="No feasible candidate met user constraints.",
            client_latency_ms=elapsed_ms,
            timestamp_utc=ts,
            response_text=(
                "Routing refused: no candidate satisfied all constraints. "
                + "; ".join(decision.relaxation_advice)
            ),
            provenance="deterministic_constraint_refusal",
        )

    feasible = decision.candidates[decision.candidates["feasible"]].copy()
    available_feasible = feasible[~feasible["Model"].isin(unavailable)]

    if available_feasible.empty:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RouterResponse(
            status="REFUSED",
            used_model=None,
            used_api_id=None,
            originally_recommended_model=decision.recommended_model,
            fallback_triggered=True,
            fallback_reason=(
                f"Primary model '{decision.recommended_model}' and all other feasible "
                "candidates are marked unavailable."
            ),
            client_latency_ms=elapsed_ms,
            timestamp_utc=ts,
            response_text="Routing refused: all feasible models are currently unavailable.",
            provenance="deterministic_fallback_refusal",
        )

    chosen = available_feasible.iloc[0]
    chosen_model = str(chosen["Model"])
    chosen_api_id = str(chosen["API ID"])
    fallback_triggered = chosen_model != decision.recommended_model

    if fallback_triggered:
        status = "FALLBACK_SIMULATED_OK"
        fb_reason = (
            f"Primary '{decision.recommended_model}' unavailable; fell back to next "
            f"lowest-energy feasible candidate '{chosen_model}'."
        )
    else:
        status = "SIMULATED_OK"
        fb_reason = None

    preview = prompt.strip().replace("\n", " ")[:140]
    sim_text = (
        f"[Simulation Mode — No live API call made]\n"
        f"Routed to: {chosen_model} (`{chosen_api_id}`)\n"
        f"Domain: {decision.domain} | Bucket: {decision.prompt_length_bucket} | "
        f"Reasoning: {prefs.reasoning_level} | max_tokens: {max_tokens}\n"
        f"Prompt preview: \"{preview}{'...' if len(prompt.strip()) > 140 else ''}\"\n\n"
        f"Estimated per-request impact (ML + documented infra factors):\n"
        f"- Energy: {chosen['pred_energy_wh']:.3f} Wh "
        f"[{chosen['pred_energy_low_wh']:.3f}, {chosen['pred_energy_high_wh']:.3f}] Wh\n"
        f"- TTFT:   {chosen['pred_latency_s']:.2f} s "
        f"[{chosen['pred_latency_low_s']:.2f}, {chosen['pred_latency_high_s']:.2f}] s\n"
        f"- Carbon: {chosen['pred_carbon_gco2e']:.3f} gCO2e\n"
        f"- Water:  {chosen['pred_water_site_ml']:.3f} mL (Site) + "
        f"{chosen['pred_water_source_ml']:.3f} mL (Source)"
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return RouterResponse(
        status=status,
        used_model=chosen_model,
        used_api_id=chosen_api_id,
        originally_recommended_model=decision.recommended_model,
        fallback_triggered=fallback_triggered,
        fallback_reason=fb_reason,
        client_latency_ms=elapsed_ms,
        timestamp_utc=ts,
        response_text=sim_text,
        provenance="simulated_router_with_ml_and_catalog_estimates",
    )
