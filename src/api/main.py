"""FastAPI application entrypoint for VERDE REST API."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import CatalogOptionsOut, HealthOut, RouteRequest, RouteResponse
from src.api.service import VerdeService
from src.router.providers import configured_providers


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.verde_service = VerdeService()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="VERDE API",
        description="Verified Environmental Routing Decision Engine REST API",
        version="1.0.0",
        lifespan=lifespan,
    )

    allowed_origins = os.getenv(
        "VERDE_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in allowed_origins if o.strip()],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_service(request: Request) -> VerdeService:
        service = getattr(request.app.state, "verde_service", None)
        if service is None:
            service = VerdeService()
            request.app.state.verde_service = service
        return service

    @app.get("/api/health", response_model=HealthOut, tags=["System"])
    def health(service: VerdeService = Depends(get_service)) -> HealthOut:
        return HealthOut(
            status="ok",
            analyzer_loaded=bool(service.analyzer_bundle),
            cached_buckets=service.cached_buckets,
            live_providers_configured=configured_providers(),
        )

    @app.get("/api/options", response_model=CatalogOptionsOut, tags=["Catalog"])
    def options(service: VerdeService = Depends(get_service)) -> CatalogOptionsOut:
        return service.get_options()

    @app.post("/api/route", response_model=RouteResponse, tags=["Routing"])
    def route_prompt(
        payload: RouteRequest,
        service: VerdeService = Depends(get_service),
    ) -> RouteResponse:
        try:
            return service.route(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/examples", tags=["Catalog"])
    def example_decisions(service: VerdeService = Depends(get_service)) -> list[dict[str, Any]]:
        examples_path = Path(service.root) / "reports" / "example_decisions.json"
        if not examples_path.is_file():
            return []
        return json.loads(examples_path.read_text(encoding="utf-8"))

    return app


app = create_app()
