export type DomainOption =
  | "coding"
  | "math"
  | "science"
  | "writing"
  | "summarization"
  | "reasoning"
  | "general";

export type ReasoningOption = "any" | "low" | "medium" | "high";
export type OutputLengthOption = "short" | "medium" | "long";
export type RiskTolerance = "prudent" | "standard";
export type ExecutionMode = "auto" | "live" | "simulation";

export interface RouteRequest {
  prompt: string;
  domain?: DomainOption | null;
  reasoning_level?: ReasoningOption | null;
  expected_output_length_bucket?: OutputLengthOption | null;
  selected_model?: string | null;
  min_quality_ratio?: number | null;
  max_latency_s?: number | null;
  max_energy_wh?: number | null;
  max_carbon_gco2e?: number | null;
  max_water_site_ml?: number | null;
  max_water_source_ml?: number | null;
  allowed_companies: string[];
  allowed_hosts: string[];
  risk_tolerance: RiskTolerance;
  unavailable_models: string[];
  execution_mode?: ExecutionMode;
  max_tokens?: number;
}

export interface PromptProfile {
  domain: string;
  effective_domain: string;
  reasoning_need: string;
  effective_reasoning_need: string;
  length_bucket: string;
  query_length_tokens: number;
  expected_output_length_bucket: string;
  confidence: number | null;
  head_confidence: Record<string, number>;
  uncertain_fields: string[];
  manual_fields: string[];
  base_quality_ratio: number;
  effective_quality_ratio: number;
}

export interface Candidate {
  model: string;
  api_id: string;
  company: string;
  host: string;
  size: string | null;
  snapshot_date: string;
  feasible: boolean;
  pareto_optimal: boolean;
  quality_benchmark_used: string | null;
  quality_score: number | null;
  energy_wh: number;
  energy_low_wh: number;
  energy_high_wh: number;
  latency_s: number;
  latency_low_s: number;
  latency_high_s: number;
  carbon_gco2e: number;
  carbon_high_gco2e: number;
  water_site_ml: number;
  water_site_high_ml: number;
  water_source_ml: number;
  water_source_high_ml: number;
  water_total_ml: number;
  rejection_reasons: string[];
}

export interface BaselineComparison {
  baseline_model: string;
  baseline_api_id: string;
  baseline_quality_score: number | null;
  baseline_energy_wh: number;
  baseline_carbon_gco2e: number;
  baseline_water_site_ml: number;
  baseline_water_source_ml: number;
  baseline_latency_s: number;
  energy_delta_wh: number;
  carbon_delta_gco2e: number;
  water_site_delta_ml: number;
  water_source_delta_ml: number;
  latency_delta_s: number;
}

export interface RouterExecution {
  status:
    | "LIVE_OK"
    | "FALLBACK_LIVE_OK"
    | "SIMULATED_OK"
    | "FALLBACK_SIMULATED_OK"
    | "REFUSED";
  used_model: string | null;
  used_api_id: string | null;
  originally_recommended_model: string | null;
  fallback_triggered: boolean;
  fallback_reason: string | null;
  client_latency_ms: number;
  timestamp_utc: string;
  response_text: string;
  provenance: string;
  live_call: boolean;
  provider: string | null;
  provider_model_id: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
}

export interface ProvenanceMap {
  energy: string;
  latency: string;
  quality: string;
  carbon: string;
  water_site: string;
  water_source: string;
  water_total: string;
  router: string;
}

export interface RouteResponse {
  status: "RECOMMENDED" | "NO_FEASIBLE_CANDIDATE";
  routing_mode: "auto" | "manual";
  recommended_model: string | null;
  recommended_api_id: string | null;
  recommended_company: string | null;
  recommended_host: string | null;
  recommended_snapshot_date: string | null;
  primary_benchmark: string | null;
  quality_threshold_tau: number;
  risk_tolerance: RiskTolerance;
  explanation: string;
  relaxation_advice: string[];
  profile: PromptProfile;
  baseline_comparison: BaselineComparison | null;
  router: RouterExecution;
  provenance: ProvenanceMap;
  candidates: Candidate[];
}

export interface ModelOption {
  model: string;
  api_id: string;
  company: string;
  host: string;
  size?: string | null;
}

export interface CatalogOptions {
  companies: string[];
  hosts: string[];
  models: ModelOption[];
  domains: DomainOption[];
  reasoning_levels: ReasoningOption[];
  output_length_buckets: OutputLengthOption[];
  snapshot_min_date: string;
  snapshot_max_date: string;
  total_candidates_short: number;
  live_providers_configured: string[];
  analyzer_heads: Record<string, unknown>;
}
