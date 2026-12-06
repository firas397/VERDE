"""Pydantic v2 request and response schemas for the VERDE FastAPI backend."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

DomainOption = Literal[
    "coding",
    "math",
    "science",
    "writing",
    "summarization",
    "reasoning",
    "general",
]
ReasoningOption = Literal["any", "low", "medium", "high"]
OutputLengthOption = Literal["short", "medium", "long"]
RiskTolerance = Literal["prudent", "standard"]
ExecutionMode = Literal["auto", "live", "simulation"]


class RouteRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=32000, description="User prompt text.")
    domain: Optional[DomainOption] = Field(
        default=None,
        description="Optional manual override for task domain; None uses PromptAnalyzer.",
    )
    reasoning_level: Optional[ReasoningOption] = Field(
        default=None,
        description="Optional manual override for reasoning need; None uses PromptAnalyzer.",
    )
    expected_output_length_bucket: Optional[OutputLengthOption] = Field(
        default=None,
        description="Optional override for expected visible output length.",
    )
    selected_model: Optional[str] = Field(
        default=None,
        description="Optional manual model name to pin; None triggers adaptive automatic routing.",
    )
    min_quality_ratio: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_latency_s: Optional[float] = Field(default=None, gt=0.0)
    max_energy_wh: Optional[float] = Field(default=None, gt=0.0)
    max_carbon_gco2e: Optional[float] = Field(default=None, gt=0.0)
    max_water_site_ml: Optional[float] = Field(default=None, gt=0.0)
    max_water_source_ml: Optional[float] = Field(default=None, gt=0.0)
    allowed_companies: list[str] = Field(default_factory=list)
    allowed_hosts: list[str] = Field(default_factory=list)
    risk_tolerance: RiskTolerance = "prudent"
    unavailable_models: list[str] = Field(default_factory=list)
    execution_mode: ExecutionMode = "auto"
    max_tokens: int = Field(default=512, ge=32, le=8192)

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Prompt must contain non-whitespace characters.")
        return value


class PromptProfileOut(BaseModel):
    domain: str
    effective_domain: str
    reasoning_need: str
    effective_reasoning_need: str
    length_bucket: str
    query_length_tokens: int
    expected_output_length_bucket: str
    confidence: Optional[float]
    head_confidence: dict[str, float]
    uncertain_fields: list[str]
    manual_fields: list[str]
    base_quality_ratio: float
    effective_quality_ratio: float


class CandidateOut(BaseModel):
    model: str
    api_id: str
    company: str
    host: str
    size: Optional[str] = None
    snapshot_date: str
    feasible: bool
    pareto_optimal: bool
    quality_benchmark_used: Optional[str]
    quality_score: Optional[float]
    energy_wh: float
    energy_low_wh: float
    energy_high_wh: float
    latency_s: float
    latency_low_s: float
    latency_high_s: float
    carbon_gco2e: float
    carbon_high_gco2e: float
    water_site_ml: float
    water_site_high_ml: float
    water_source_ml: float
    water_source_high_ml: float
    water_total_ml: float
    rejection_reasons: list[str]


class BaselineComparisonOut(BaseModel):
    baseline_model: str
    baseline_api_id: str
    baseline_quality_score: Optional[float]
    baseline_energy_wh: float
    baseline_carbon_gco2e: float
    baseline_water_site_ml: float
    baseline_water_source_ml: float
    baseline_latency_s: float
    energy_delta_wh: float
    carbon_delta_gco2e: float
    water_site_delta_ml: float
    water_source_delta_ml: float
    latency_delta_s: float


class RouterResponseOut(BaseModel):
    status: Literal[
        "LIVE_OK",
        "FALLBACK_LIVE_OK",
        "SIMULATED_OK",
        "FALLBACK_SIMULATED_OK",
        "REFUSED",
    ]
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


class ProvenanceOut(BaseModel):
    energy: str
    latency: str
    quality: str
    carbon: str
    water_site: str
    water_source: str
    water_total: str
    router: str


class RouteResponse(BaseModel):
    status: Literal["RECOMMENDED", "NO_FEASIBLE_CANDIDATE"]
    routing_mode: Literal["auto", "manual"] = "auto"
    recommended_model: Optional[str]
    recommended_api_id: Optional[str]
    recommended_company: Optional[str]
    recommended_host: Optional[str]
    recommended_snapshot_date: Optional[str]
    primary_benchmark: Optional[str]
    quality_threshold_tau: float
    risk_tolerance: RiskTolerance
    explanation: str
    relaxation_advice: list[str]
    profile: PromptProfileOut
    baseline_comparison: Optional[BaselineComparisonOut]
    router: RouterResponseOut
    provenance: ProvenanceOut
    candidates: list[CandidateOut]


class ModelOptionOut(BaseModel):
    model: str
    api_id: str
    company: str
    host: str
    size: Optional[str] = None


class CatalogOptionsOut(BaseModel):
    companies: list[str]
    hosts: list[str]
    models: list[ModelOptionOut]
    domains: list[str]
    reasoning_levels: list[str]
    output_length_buckets: list[str]
    snapshot_min_date: str
    snapshot_max_date: str
    total_candidates_short: int
    live_providers_configured: list[str]
    analyzer_heads: dict[str, dict]


class HealthOut(BaseModel):
    status: Literal["ok"]
    analyzer_loaded: bool
    cached_buckets: list[str]
    live_providers_configured: list[str]
