"""Verification tests for Phase 7 simulation router and Phase 8 Streamlit app."""

from __future__ import annotations

from pathlib import Path

from src.decision.constraints import UserPreferences
from src.decision.optimizer import score_and_select
from src.router.simulator import simulate_route_and_generate

ROOT = Path(__file__).resolve().parents[1]


def test_simulation_router_normal_and_fallback() -> None:
    prompt = "Write a Python function to parse JSON logs."
    prefs = UserPreferences(domain="coding", min_quality_ratio=0.80, max_latency_s=15.0)
    decision = score_and_select(prompt, prefs, project_root=ROOT)
    assert decision.status == "RECOMMENDED"

    # Normal execution
    res_ok = simulate_route_and_generate(prompt, decision, prefs)
    assert res_ok.status == "SIMULATED_OK"
    assert res_ok.used_model == decision.recommended_model
    assert not res_ok.fallback_triggered

    # Simulate primary unavailable -> fallback to next feasible model
    res_fb = simulate_route_and_generate(
        prompt,
        decision,
        prefs,
        unavailable_models=[decision.recommended_model],
    )
    assert res_fb.status == "FALLBACK_SIMULATED_OK"
    assert res_fb.fallback_triggered
    assert res_fb.used_model != decision.recommended_model

    # All feasible unavailable -> explicit refusal
    all_feasible = decision.candidates.loc[decision.candidates["feasible"], "Model"].tolist()
    res_refused = simulate_route_and_generate(prompt, decision, prefs, unavailable_models=all_feasible)
    assert res_refused.status == "REFUSED"
    assert res_refused.used_model is None


def test_streamlit_app_compiles_cleanly() -> None:
    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    compile(app_source, str(ROOT / "app.py"), "exec")
