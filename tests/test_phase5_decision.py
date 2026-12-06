"""Verification tests for Phase 5 deterministic Decision Engine."""

from __future__ import annotations

import json
from pathlib import Path

from src.decision.constraints import UserPreferences
from src.decision.optimizer import score_and_select

ROOT = Path(__file__).resolve().parents[1]


def test_decision_engine_recommends_feasible_model_with_provenance() -> None:
    res = score_and_select(
        prompt_text="Write a clean Python parser for CSV files.",
        prefs=UserPreferences(domain="coding", min_quality_ratio=0.80, max_latency_s=15.0),
        project_root=ROOT,
    )
    assert res.status == "RECOMMENDED"
    assert res.recommended_model is not None
    assert "predicted_ml_conformal" in res.explanation
    assert "calculated_from_ml_energy_and_documented_CIF" in res.explanation
    assert "calculated_from_ml_energy_and_documented_WUE_site_PUE" in res.explanation
    assert "calculated_from_ml_energy_and_documented_WUE_source" in res.explanation

    feasible = res.candidates[res.candidates["feasible"]]
    assert not feasible.empty
    assert (feasible["quality_score"] >= res.quality_threshold_tau).all()
    assert (feasible["pred_latency_high_s"] <= 15.0).all()
    assert feasible["pareto_optimal"].any()


def test_decision_engine_refuses_when_no_candidate_is_feasible() -> None:
    res = score_and_select(
        prompt_text="Design a compiler.",
        prefs=UserPreferences(domain="coding", min_quality_ratio=0.99, max_latency_s=0.05, max_energy_wh=0.01),
        project_root=ROOT,
    )
    assert res.status == "NO_FEASIBLE_CANDIDATE"
    assert res.recommended_model is None
    assert len(res.relaxation_advice) > 0


def test_example_decisions_report_exists() -> None:
    path = ROOT / "reports" / "example_decisions.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data) == 4
    assert data[0]["status"] == "RECOMMENDED"
    assert data[-1]["status"] == "NO_FEASIBLE_CANDIDATE"
