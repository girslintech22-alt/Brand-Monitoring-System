"""FastAPI application for brand intelligence analysis."""

from __future__ import annotations

from dataclasses import asdict
from typing import Protocol

from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ingestion.reddit_client import RedditClient
from orchestrator.runner import BrandIntelligenceRunner as OrchestratorRunner
from orchestrator.runner import OrchestratorResponse


class RunnerProtocol(Protocol):
    """Protocol for the orchestrator used by the API layer."""

    def run_brand_query(
        self,
        query: str,
        limit: int = 25,
        use_llm: bool = True,
    ) -> OrchestratorResponse:
        """Run brand analysis for a query."""


class AnalyzeRequest(BaseModel):
    """Request body for on-demand brand analysis."""

    brand: str
    limit: int = 25


def create_app(runner: RunnerProtocol | None = None) -> FastAPI:
    """Create the FastAPI application with an optional injected runner."""

    app = FastAPI(title="AI Brand Reputation Monitoring Agent")
    app.state.runner = runner or _build_default_runner()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/analyze")
    def analyze(request: AnalyzeRequest) -> JSONResponse:
        active_runner = app.state.runner
        if active_runner is None:
            return JSONResponse(
                status_code=503,
                content={"detail": "Orchestrator runner is not configured."},
            )

        response = active_runner.run_brand_query(
            query=request.brand,
            limit=request.limit,
        )
        payload = jsonable_encoder(asdict(response))
        status_code = 400 if response.status == "empty_query" else 200
        return JSONResponse(status_code=status_code, content=payload)

    return app


def _build_default_runner() -> OrchestratorRunner | None:
    """Construct the default orchestrator runner for application startup."""

    try:
        return OrchestratorRunner(ingestion_client=RedditClient())
    except Exception:
        return None


app = create_app()
