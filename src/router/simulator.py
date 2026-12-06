"""Phase 7 LLM router supporting live Groq/OpenRouter calls and deterministic simulation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Optional

from src.decision.constraints import UserPreferences
from src.decision.optimizer import DecisionResult
from src.router.providers import (
    ProviderCallError,
    call_provider_chat,
    configured_providers,
    resolve_provider_targets,
)


@dataclass(frozen=True)
class RouterResponse:
    status: str  # "LIVE_OK" | "FALLBACK_LIVE_OK" | "SIMULATED_OK" | "FALLBACK_SIMULATED_OK" | "REFUSED"
    used_model: Optional[str]
    used_api_id: Optional[str]
    originally_recommended_model: Optional[str]
    fallback_triggered: bool
    fallback_reason: Optional[str]
    client_latency_ms: float
    timestamp_utc: str
    response_text: str
    provenance: str
    live_call: bool = False
    provider: Optional[str] = None
    provider_model_id: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None


def simulate_route_and_generate(
    prompt: str,
    decision: DecisionResult,
    prefs: UserPreferences,
    unavailable_models: Iterable[str] = (),
    max_tokens: int = 512,
) -> RouterResponse:
    """Simulate LLM routing using DecisionResult with explicit unavailability fallback."""
    return route_and_generate(
        prompt=prompt,
        decision=decision,
        prefs=prefs,
        unavailable_models=unavailable_models,
        max_tokens=max_tokens,
        execution_mode="simulation",
    )


def route_and_generate(
    prompt: str,
    decision: DecisionResult,
    prefs: UserPreferences,
    unavailable_models: Iterable[str] = (),
    max_tokens: int = 512,
    execution_mode: str = "auto",  # "auto" | "live" | "simulation"
    pinned_model: Optional[str] = None,
) -> RouterResponse:
    """Route to live Groq/OpenRouter APIs (with feasible fallback) or simulation mode."""
    t0 = time.perf_counter()
    unavailable = set(unavailable_models)
    ts = datetime.now(timezone.utc).isoformat()

    if pinned_model is not None:
        matched = decision.candidates[decision.candidates["Model"] == pinned_model].copy()
        if matched.empty:
            raise ValueError(f"Requested model '{pinned_model}' not found in active catalog.")
        available_feasible = matched[~matched["Model"].isin(unavailable)]
        primary_model = pinned_model
    else:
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
        primary_model = decision.recommended_model

    if available_feasible.empty:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return RouterResponse(
            status="REFUSED",
            used_model=None,
            used_api_id=None,
            originally_recommended_model=primary_model,
            fallback_triggered=True,
            fallback_reason=(
                f"Primary model '{primary_model}' and all other feasible "
                "candidates are marked unavailable."
            ),
            client_latency_ms=elapsed_ms,
            timestamp_utc=ts,
            response_text="Routing refused: all feasible models are currently unavailable.",
            provenance="deterministic_fallback_refusal",
        )

    use_live = execution_mode == "live" or (
        execution_mode == "auto" and len(configured_providers()) > 0
    )

    if use_live:
        errors: list[str] = []
        for _, candidate in available_feasible.iterrows():
            cand_model = str(candidate["Model"])
            cand_api_id = str(candidate["API ID"])
            cand_company = str(candidate["Company"])
            targets = resolve_provider_targets(cand_model, cand_api_id, cand_company)
            if not targets:
                errors.append(f"{cand_model}: no configured provider target")
                continue

            for target in targets:
                try:
                    res = call_provider_chat(
                        target=target,
                        prompt=prompt,
                        reasoning_level=prefs.reasoning_level,
                        max_tokens=max_tokens,
                    )
                    fb_triggered = cand_model != primary_model or bool(errors)
                    fb_reason = (
                        f"Fallback to '{cand_model}' via {res.provider} ({res.model_slug}): "
                        + "; ".join(errors[:2])
                        if fb_triggered
                        else None
                    )
                    return RouterResponse(
                        status="FALLBACK_LIVE_OK" if fb_triggered else "LIVE_OK",
                        used_model=cand_model,
                        used_api_id=cand_api_id,
                        originally_recommended_model=primary_model,
                        fallback_triggered=fb_triggered,
                        fallback_reason=fb_reason,
                        client_latency_ms=res.client_latency_ms,
                        timestamp_utc=ts,
                        response_text=res.content,
                        provenance=f"live_api_{res.provider}_response_with_snapshot_impact_estimates",
                        live_call=True,
                        provider=res.provider,
                        provider_model_id=res.model_slug,
                        prompt_tokens=res.prompt_tokens,
                        completion_tokens=res.completion_tokens,
                    )
                except ProviderCallError as exc:
                    errors.append(f"{cand_model} [{target.provider}/{target.model_slug}]: {exc}")

        if execution_mode == "live":
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return RouterResponse(
                status="REFUSED",
                used_model=None,
                used_api_id=None,
                originally_recommended_model=primary_model,
                fallback_triggered=True,
                fallback_reason="All live provider calls failed: " + " | ".join(errors[:3]),
                client_latency_ms=elapsed_ms,
                timestamp_utc=ts,
                response_text="Live routing failed for all feasible candidates:\n" + "\n".join(errors[:5]),
                provenance="live_provider_error_refusal",
            )

    # Simulation mode (or auto mode with no configured API keys)
    chosen = available_feasible.iloc[0]
    chosen_model = str(chosen["Model"])
    chosen_api_id = str(chosen["API ID"])
    fallback_triggered = chosen_model != primary_model

    if fallback_triggered:
        status = "FALLBACK_SIMULATED_OK"
        fb_reason = (
            f"Primary '{primary_model}' unavailable; fell back to next "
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
        f"Snapshot-based per-request impact (documented infra factors):\n"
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
        originally_recommended_model=primary_model,
        fallback_triggered=fallback_triggered,
        fallback_reason=fb_reason,
        client_latency_ms=elapsed_ms,
        timestamp_utc=ts,
        response_text=sim_text,
        provenance="simulated_router_with_snapshot_catalog_values",
    )
