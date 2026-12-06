"""Verification tests for Phase 5 deterministic Decision Engine."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.decision.constraints import UserPreferences
from src.decision.optimizer import score_and_select
from src.decision.profile import PromptProfile

ROOT = Path(__file__).resolve().parents[1]


def test_decision_engine_recommends_feasible_model_with_provenance() -> None:
    res = score_and_select(
        prompt_text="Write a clean Python parser for CSV files.",
        prefs=UserPreferences(domain="coding", min_quality_ratio=0.80, max_latency_s=15.0),
        project_root=ROOT,
    )
    assert res.status == "RECOMMENDED"
    assert res.recommended_model is not None
    assert "snapshot-derived estimate at" in res.explanation
    assert "measured at snapshot" in res.explanation
    assert "calculated_from_snapshot_energy_estimate_and_documented_CIF" in res.explanation
    assert "calculated_from_snapshot_energy_estimate_and_documented_WUE_site_PUE" in res.explanation
    assert "calculated_from_snapshot_energy_estimate_and_documented_WUE_source" in res.explanation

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


def test_prompt_profile_domain_changes_selected_model(monkeypatch) -> None:
    candidates = pd.DataFrame([
        {
            "Model": "Coding Model",
            "API ID": "coding-api",
            "Company": "Company A",
            "Host": "Host A",
            "length": "Short",
            "SnapshotDate": "2026-10-01",
            "Mean Combined Energy (Wh)": 1.0,
            "Mean Min Energy (Wh)": 0.9,
            "Mean Max Energy (Wh)": 1.1,
            "First AnswerToken (s)": 1.0,
            "CIF": 0.5,
            "WUE (Site)": 0.2,
            "WUE (Source)": 0.3,
            "PUE": 1.2,
            "LiveCodeBench (Coding)": 80.0,
            "AIME 2025 (Competition Math)": 20.0,
            "reasoning_effort_ordinal": 0,
            "is_reasoning_family": 0,
        },
        {
            "Model": "Math Model",
            "API ID": "math-api",
            "Company": "Company B",
            "Host": "Host B",
            "length": "Short",
            "SnapshotDate": "2026-10-01",
            "Mean Combined Energy (Wh)": 2.0,
            "Mean Min Energy (Wh)": 1.8,
            "Mean Max Energy (Wh)": 2.2,
            "First AnswerToken (s)": 1.2,
            "CIF": 0.5,
            "WUE (Site)": 0.2,
            "WUE (Source)": 0.3,
            "PUE": 1.2,
            "LiveCodeBench (Coding)": 20.0,
            "AIME 2025 (Competition Math)": 90.0,
            "reasoning_effort_ordinal": 0,
            "is_reasoning_family": 0,
        },
    ])
    monkeypatch.setattr(
        "src.decision.optimizer.load_candidate_snapshot",
        lambda *args, **kwargs: candidates.copy(),
    )

    def profile(domain: str) -> PromptProfile:
        return PromptProfile(
            domain=domain,
            reasoning_need="low",
            length_bucket="Short",
            expected_output_length_bucket="short",
            confidence=0.95,
            head_confidence={"domain": 0.95, "reasoning_need": 0.95},
        )

    coding = score_and_select(
        "Solve the task.",
        UserPreferences(domain="coding", min_quality_ratio=0.8, reasoning_level="low"),
        profile=profile("coding"),
        project_root=ROOT,
    )
    math = score_and_select(
        "Solve the task.",
        UserPreferences(domain="math", min_quality_ratio=0.8, reasoning_level="low"),
        profile=profile("math"),
        project_root=ROOT,
    )

    assert coding.recommended_model == "Coding Model"
    assert math.recommended_model == "Math Model"
