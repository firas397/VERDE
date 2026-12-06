"""Service layer orchestrating PromptAnalyzer, Decision Engine, and Simulation Router."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import pandas as pd

from src.api.schemas import (
    BaselineComparisonOut,
    CandidateOut,
    CatalogOptionsOut,
    ModelOptionOut,
    PromptProfileOut,
    ProvenanceOut,
    RouteRequest,
    RouteResponse,
    RouterResponseOut,
)
from src.decision.catalog import infer_length_bucket, load_candidate_snapshot
from src.decision.constraints import UserPreferences
from src.decision.optimizer import score_and_select
from src.decision.profile import (
    apply_manual_overrides,
    effective_quality_ratio,
    effective_selection_values,
)
from src.models.impact_calculator import (
    PROVENANCE_CARBON,
    PROVENANCE_ENERGY,
    PROVENANCE_WATER_COMBINED,
    PROVENANCE_WATER_SITE,
    PROVENANCE_WATER_SOURCE,
)
from src.models.prompt_analyzer import analyze_prompt, load_prompt_analyzer
from src.router.providers import configured_providers
from src.router.simulator import route_and_generate


class VerdeService:
    """In-memory service holding the calibrated PromptAnalyzer and cached catalog snapshots."""

    def __init__(self, project_root: Path | None = None) -> None:
        self.root = (project_root or Path(__file__).resolve().parents[2]).resolve()
        load_dotenv(self.root / ".env", override=False)
        self.analyzer_bundle: dict[str, Any] = load_prompt_analyzer(
            self.root / "artifacts" / "prompt_analyzer.joblib"
        )
        self.cached_buckets: list[str] = []
        for bucket in ("Short", "Medium", "Long", "Extra Long"):
            snap = load_candidate_snapshot(self.root, length_bucket=bucket)
            if not snap.empty:
                self.cached_buckets.append(bucket)

        feat_meta = pd.read_parquet(
            self.root / "data" / "processed" / "features_energy.parquet",
            columns=["SnapshotDate", "Company", "Host"],
        )
        self.companies = sorted(feat_meta["Company"].unique().tolist())
        self.hosts = sorted(feat_meta["Host"].unique().tolist())
        self.snapshot_min_date = str(pd.to_datetime(feat_meta["SnapshotDate"]).min().date())
        self.snapshot_max_date = str(pd.to_datetime(feat_meta["SnapshotDate"]).max().date())

        meta_path = self.root / "reports" / "prompt_analyzer_metadata.json"
        if meta_path.is_file():
            self.analyzer_metadata = json.loads(meta_path.read_text(encoding="utf-8")).get("heads", {})
        else:
            self.analyzer_metadata = {}

    def get_options(self) -> CatalogOptionsOut:
        short_snap = load_candidate_snapshot(self.root, length_bucket="Short")
        unique_models = (
            short_snap.sort_values("Model")
            .drop_duplicates(subset=["Model"], keep="first")
        )
        model_options = [
            ModelOptionOut(
                model=str(row["Model"]),
                api_id=str(row["API ID"]),
                company=str(row["Company"]),
                host=str(row["Host"]),
                size=str(row["Size"]) if pd.notna(row.get("Size")) else None,
            )
            for _, row in unique_models.iterrows()
        ]
        return CatalogOptionsOut(
            companies=self.companies,
            hosts=self.hosts,
            models=model_options,
            domains=["coding", "math", "science", "writing", "summarization", "reasoning", "general"],
            reasoning_levels=["any", "low", "medium", "high"],
            output_length_buckets=["short", "medium", "long"],
            snapshot_min_date=self.snapshot_min_date,
            snapshot_max_date=self.snapshot_max_date,
            total_candidates_short=int(len(short_snap)),
            live_providers_configured=configured_providers(),
            analyzer_heads=self.analyzer_metadata,
        )

    def route(self, req: RouteRequest) -> RouteResponse:
        prompt_length_bucket, query_len = infer_length_bucket(req.prompt)
        analyzed_profile = analyze_prompt(
            req.prompt,
            prompt_length_bucket=prompt_length_bucket,
            bundle=self.analyzer_bundle,
        )
        profile = apply_manual_overrides(
            analyzed_profile,
            domain=req.domain,
            reasoning_need=req.reasoning_level,
            expected_output_length_bucket=req.expected_output_length_bucket,
        )
        effective_domain, effective_reasoning = effective_selection_values(profile)

        # Adaptive automatic routing policy when user leaves quality/latency unconstrained
        if req.selected_model is None and req.min_quality_ratio is None and req.max_latency_s is None:
            if effective_reasoning == "low":
                base_ratio = 0.45
                auto_max_latency: float | None = 3.0
            elif effective_reasoning == "medium":
                base_ratio = 0.75
                auto_max_latency = 15.0
            elif effective_reasoning == "high":
                base_ratio = 0.85
                auto_max_latency = None
            else:
                base_ratio = 0.80
                auto_max_latency = None
        else:
            base_ratio = req.min_quality_ratio if req.min_quality_ratio is not None else 0.80
            auto_max_latency = req.max_latency_s

        effective_ratio = effective_quality_ratio(base_ratio, profile)

        prefs = UserPreferences(
            domain=effective_domain,
            min_quality_ratio=effective_ratio,
            max_latency_s=auto_max_latency,
            reasoning_level=effective_reasoning,
            max_energy_wh=req.max_energy_wh,
            max_carbon_gco2e=req.max_carbon_gco2e,
            max_water_site_ml=req.max_water_site_ml,
            max_water_source_ml=req.max_water_source_ml,
            allowed_companies=tuple(req.allowed_companies),
            allowed_hosts=tuple(req.allowed_hosts),
            risk_tolerance=req.risk_tolerance,
        )

        decision = score_and_select(
            prompt_text=req.prompt,
            prefs=prefs,
            profile=profile,
            project_root=self.root,
        )
        router_res = route_and_generate(
            prompt=req.prompt,
            decision=decision,
            prefs=prefs,
            unavailable_models=req.unavailable_models,
            max_tokens=req.max_tokens,
            execution_mode=req.execution_mode,
            pinned_model=req.selected_model,
        )

        cands_df = decision.candidates
        candidate_items: list[CandidateOut] = []
        if not cands_df.empty:
            for _, row in cands_df.iterrows():
                q_val = row.get("quality_score")
                candidate_items.append(
                    CandidateOut(
                        model=str(row["Model"]),
                        api_id=str(row["API ID"]),
                        company=str(row["Company"]),
                        host=str(row["Host"]),
                        size=str(row["Size"]) if pd.notna(row.get("Size")) else None,
                        snapshot_date=str(pd.to_datetime(row["SnapshotDate"]).date()),
                        feasible=bool(row["feasible"]),
                        pareto_optimal=bool(row["pareto_optimal"]),
                        quality_benchmark_used=(
                            str(row["quality_benchmark_used"])
                            if pd.notna(row.get("quality_benchmark_used"))
                            else None
                        ),
                        quality_score=float(q_val) if pd.notna(q_val) else None,
                        energy_wh=float(row["pred_energy_wh"]),
                        energy_low_wh=float(row["pred_energy_low_wh"]),
                        energy_high_wh=float(row["pred_energy_high_wh"]),
                        latency_s=float(row["pred_latency_s"]),
                        latency_low_s=float(row["pred_latency_low_s"]),
                        latency_high_s=float(row["pred_latency_high_s"]),
                        carbon_gco2e=float(row["pred_carbon_gco2e"]),
                        carbon_high_gco2e=float(row["pred_carbon_high_gco2e"]),
                        water_site_ml=float(row["pred_water_site_ml"]),
                        water_site_high_ml=float(row["pred_water_site_high_ml"]),
                        water_source_ml=float(row["pred_water_source_ml"]),
                        water_source_high_ml=float(row["pred_water_source_high_ml"]),
                        water_total_ml=float(row["pred_water_total_ml"]),
                        rejection_reasons=list(row["rejection_reasons"]),
                    )
                )

        baseline_comp: BaselineComparisonOut | None = None
        if router_res.used_model is not None and not cands_df.empty:
            winner_matches = cands_df[
                (cands_df["Model"] == router_res.used_model)
                & (cands_df["API ID"].astype(str) == str(router_res.used_api_id))
            ]
            valid_q = cands_df[cands_df["feasible"]].dropna(subset=["quality_score"])
            if valid_q.empty:
                valid_q = cands_df.dropna(subset=["quality_score"])
            if not winner_matches.empty and not valid_q.empty:
                w = winner_matches.iloc[0]
                b0 = valid_q.sort_values(
                    ["quality_score", "pred_energy_wh"],
                    ascending=[False, True],
                ).iloc[0]
                baseline_comp = BaselineComparisonOut(
                    baseline_model=str(b0["Model"]),
                    baseline_api_id=str(b0["API ID"]),
                    baseline_quality_score=float(b0["quality_score"]),
                    baseline_energy_wh=float(b0["pred_energy_wh"]),
                    baseline_carbon_gco2e=float(b0["pred_carbon_gco2e"]),
                    baseline_water_site_ml=float(b0["pred_water_site_ml"]),
                    baseline_water_source_ml=float(b0["pred_water_source_ml"]),
                    baseline_latency_s=float(b0["pred_latency_s"]),
                    energy_delta_wh=float(w["pred_energy_wh"] - b0["pred_energy_wh"]),
                    carbon_delta_gco2e=float(w["pred_carbon_gco2e"] - b0["pred_carbon_gco2e"]),
                    water_site_delta_ml=float(w["pred_water_site_ml"] - b0["pred_water_site_ml"]),
                    water_source_delta_ml=float(w["pred_water_source_ml"] - b0["pred_water_source_ml"]),
                    latency_delta_s=float(w["pred_latency_s"] - b0["pred_latency_s"]),
                )

        routing_mode = "manual" if req.selected_model is not None else "auto"
        winner_company = decision.recommended_company
        winner_host = decision.recommended_host
        winner_snapshot = decision.recommended_snapshot_date
        explanation = decision.explanation

        if req.selected_model is not None:
            if router_res.used_model is not None:
                final_status = "RECOMMENDED"
                matched_winner = cands_df[
                    (cands_df["Model"] == router_res.used_model)
                    & (cands_df["API ID"].astype(str) == str(router_res.used_api_id))
                ]
                if not matched_winner.empty:
                    w_row = matched_winner.iloc[0]
                    winner_company = str(w_row["Company"])
                    winner_host = str(w_row["Host"])
                    winner_snapshot = str(pd.to_datetime(w_row["SnapshotDate"]).date())
                    explanation = (
                        f"Manual selection: pinned {router_res.used_model} ({winner_company} via {winner_host}, "
                        f"snapshot {winner_snapshot}). Estimated energy {w_row['pred_energy_wh']:.3f} Wh, "
                        f"TTFT {w_row['pred_latency_s']:.2f} s, Carbon {w_row['pred_carbon_gco2e']:.3f} gCO2e."
                    )
                else:
                    explanation = f"Manual selection: pinned {router_res.used_model}."
            else:
                final_status = "NO_FEASIBLE_CANDIDATE"
                winner_company = None
                winner_host = None
                winner_snapshot = None
                explanation = router_res.fallback_reason or (
                    f"Pinned model '{req.selected_model}' could not be executed."
                )
        else:
            final_status = decision.status

        return RouteResponse(
            status=final_status,  # type: ignore[arg-type]
            routing_mode=routing_mode,
            recommended_model=router_res.used_model if req.selected_model is not None else decision.recommended_model,
            recommended_api_id=router_res.used_api_id if req.selected_model is not None else decision.recommended_api_id,
            recommended_company=winner_company,
            recommended_host=winner_host,
            recommended_snapshot_date=winner_snapshot,
            primary_benchmark=decision.primary_benchmark,
            quality_threshold_tau=decision.quality_threshold_tau,
            risk_tolerance=req.risk_tolerance,
            explanation=explanation,
            relaxation_advice=decision.relaxation_advice,
            profile=PromptProfileOut(
                domain=profile.domain,
                effective_domain=effective_domain,
                reasoning_need=profile.reasoning_need,
                effective_reasoning_need=effective_reasoning,
                length_bucket=profile.length_bucket,
                query_length_tokens=query_len,
                expected_output_length_bucket=profile.expected_output_length_bucket,
                confidence=profile.confidence,
                head_confidence=profile.head_confidence,
                uncertain_fields=list(profile.uncertain_fields),
                manual_fields=list(profile.manual_fields),
                base_quality_ratio=base_ratio,
                effective_quality_ratio=effective_ratio,
            ),
            baseline_comparison=baseline_comp,
            router=RouterResponseOut(
                status=router_res.status,  # type: ignore[arg-type]
                used_model=router_res.used_model,
                used_api_id=router_res.used_api_id,
                originally_recommended_model=router_res.originally_recommended_model,
                fallback_triggered=router_res.fallback_triggered,
                fallback_reason=router_res.fallback_reason,
                client_latency_ms=router_res.client_latency_ms,
                timestamp_utc=router_res.timestamp_utc,
                response_text=router_res.response_text,
                provenance=router_res.provenance,
                live_call=router_res.live_call,
                provider=router_res.provider,
                provider_model_id=router_res.provider_model_id,
                prompt_tokens=router_res.prompt_tokens,
                completion_tokens=router_res.completion_tokens,
            ),
            provenance=ProvenanceOut(
                energy=PROVENANCE_ENERGY,
                latency="measured_at_snapshot",
                quality="measured_benchmark",
                carbon=PROVENANCE_CARBON,
                water_site=PROVENANCE_WATER_SITE,
                water_source=PROVENANCE_WATER_SOURCE,
                water_total=PROVENANCE_WATER_COMBINED,
                router=router_res.provenance,
            ),
            candidates=candidate_items,
        )
