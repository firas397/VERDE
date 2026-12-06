"""Integration tests for the VERDE FastAPI REST API."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import create_app


def test_health_and_options_endpoints() -> None:
    app = create_app()
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_data = health.json()
        assert h_data["status"] == "ok"
        assert h_data["analyzer_loaded"] is True
        assert "Short" in h_data["cached_buckets"]
        assert "groq" in h_data["live_providers_configured"]
        assert "openrouter" in h_data["live_providers_configured"]

        opts = client.get("/api/options")
        assert opts.status_code == 200
        o_data = opts.json()
        assert len(o_data["companies"]) > 0
        assert len(o_data["hosts"]) > 0
        assert "coding" in o_data["domains"]
        assert o_data["total_candidates_short"] > 0


def test_route_prompt_recommended_and_override() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/route",
            json={
                "prompt": "Write a Python function to parse CSV files with unit tests.",
                "domain": "coding",
                "reasoning_level": "low",
                "min_quality_ratio": 0.80,
                "max_latency_s": 15.0,
                "execution_mode": "simulation",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "RECOMMENDED"
        assert data["recommended_model"] is not None
        assert data["profile"]["effective_domain"] == "coding"
        assert "domain" in data["profile"]["manual_fields"]
        assert data["baseline_comparison"] is not None
        assert data["router"]["status"] == "SIMULATED_OK"
        assert len(data["candidates"]) > 0


def test_route_prompt_fallback_and_refusal_and_validation() -> None:
    app = create_app()
    with TestClient(app) as client:
        first = client.post(
            "/api/route",
            json={
                "prompt": "Write a Python script to sort a list.",
                "domain": "coding",
                "reasoning_level": "low",
                "min_quality_ratio": 0.80,
                "execution_mode": "simulation",
            },
        ).json()
        winner = first["recommended_model"]
        assert winner is not None

        fb = client.post(
            "/api/route",
            json={
                "prompt": "Write a Python script to sort a list.",
                "domain": "coding",
                "reasoning_level": "low",
                "min_quality_ratio": 0.80,
                "unavailable_models": [winner],
                "execution_mode": "simulation",
            },
        )
        assert fb.status_code == 200
        fb_data = fb.json()
        assert fb_data["router"]["status"] == "FALLBACK_SIMULATED_OK"
        assert fb_data["router"]["fallback_triggered"] is True
        assert fb_data["router"]["used_model"] != winner

        refused = client.post(
            "/api/route",
            json={
                "prompt": "Design a distributed database.",
                "domain": "coding",
                "min_quality_ratio": 0.99,
                "max_latency_s": 0.01,
                "max_energy_wh": 0.001,
            },
        )
        assert refused.status_code == 200
        r_data = refused.json()
        assert r_data["status"] == "NO_FEASIBLE_CANDIDATE"
        assert r_data["router"]["status"] == "REFUSED"
        assert len(r_data["relaxation_advice"]) > 0

        blank = client.post("/api/route", json={"prompt": "   "})
        assert blank.status_code == 422

        examples = client.get("/api/examples")
        assert examples.status_code == 200
        assert len(examples.json()) == 4


def test_route_prompt_live_mode_mocked(monkeypatch) -> None:
    from src.router.providers import ProviderResult

    def fake_call(target, prompt, reasoning_level="any", max_tokens=512, timeout_s=45.0):
        return ProviderResult(
            provider=target.provider,
            model_slug=target.model_slug,
            content="Live mocked answer",
            client_latency_ms=42.5,
            prompt_tokens=12,
            completion_tokens=4,
        )

    monkeypatch.setattr("src.router.simulator.call_provider_chat", fake_call)
    app = create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/route",
            json={
                "prompt": "Say hi",
                "domain": "general",
                "reasoning_level": "low",
                "allowed_companies": ["Meta"],
                "min_quality_ratio": 0.2,
                "execution_mode": "live",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["router"]["live_call"] is True
        assert data["router"]["status"] == "LIVE_OK"
        assert data["router"]["provider"] in {"groq", "openrouter"}
        assert data["router"]["response_text"] == "Live mocked answer"
