"""Phase 5 runner: evaluate representative decision scenarios and export example_decisions.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.decision.constraints import UserPreferences
from src.decision.optimizer import score_and_select


def run_phase5(project_root: Path | None = None) -> Path:
    root = project_root or Path(__file__).resolve().parents[2]
    reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    scenarios: list[tuple[str, str, UserPreferences]] = [
        (
            "coding_prudent_fast",
            "Write a Python function to validate and clean a CSV dataset with unit tests.",
            UserPreferences(domain="coding", min_quality_ratio=0.80, max_latency_s=15.0, risk_tolerance="prudent"),
        ),
        (
            "math_high_reasoning",
            "Prove that there are infinitely many primes congruent to 3 mod 4.",
            UserPreferences(domain="math", min_quality_ratio=0.85, reasoning_level="high", risk_tolerance="prudent"),
        ),
        (
            "science_low_carbon",
            "Explain how datacenter PUE and WUE affect lifecycle emissions of LLM inference.",
            UserPreferences(domain="science", min_quality_ratio=0.80, max_carbon_gco2e=2.5, risk_tolerance="prudent"),
        ),
        (
            "impossible_constraints_refusal",
            "Solve a complex multi-file distributed systems bug.",
            UserPreferences(domain="coding", min_quality_ratio=0.99, max_latency_s=0.1, max_energy_wh=0.05),
        ),
    ]

    output_records: list[dict[str, Any]] = []
    for scenario_id, prompt, prefs in scenarios:
        res = score_and_select(prompt, prefs, project_root=root)
        top_candidates = []
        if not res.candidates.empty:
            cols = [
                "Model",
                "Company",
                "Host",
                "feasible",
                "pareto_optimal",
                "quality_benchmark_used",
                "quality_score",
                "pred_energy_wh",
                "pred_energy_low_wh",
                "pred_energy_high_wh",
                "pred_latency_s",
                "pred_latency_high_s",
                "pred_carbon_gco2e",
                "pred_water_site_ml",
                "pred_water_source_ml",
                "rejection_reasons",
            ]
            top_candidates = res.candidates[cols].head(5).to_dict(orient="records")

        output_records.append({
            "scenario_id": scenario_id,
            "status": res.status,
            "prompt_length_bucket": res.prompt_length_bucket,
            "domain": res.domain,
            "primary_benchmark": res.primary_benchmark,
            "quality_threshold_tau": res.quality_threshold_tau,
            "risk_tolerance": res.risk_tolerance,
            "recommended_model": res.recommended_model,
            "recommended_api_id": res.recommended_api_id,
            "recommended_snapshot_date": res.recommended_snapshot_date,
            "explanation": res.explanation,
            "relaxation_advice": res.relaxation_advice,
            "top_candidates": top_candidates,
        })
        print(f"[{scenario_id}] {res.status} -> {res.recommended_model}")

    out_path = reports_dir / "example_decisions.json"
    out_path.write_text(json.dumps(output_records, indent=2), encoding="utf-8")
    print(f"Saved Phase 5 decisions: {out_path}")
    return out_path


if __name__ == "__main__":
    run_phase5()
