# src/routers/health.py
import os
import time

from fastapi import APIRouter, Request

from src.models.responses import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    uptime = round(time.time() - req.app.state.start_time, 1)

    # Run dependency checks
    checks: dict = {}

    # Check LLM provider reachability (book: Anthropic models.list())
    try:
        await req.app.state.llm.models.list()
        checks["llm_provider"] = "ok"
    except Exception as e:
        checks["llm_provider"] = f"error: {e}"

    return HealthResponse(
        status="ok" if all(v == "ok" for v in checks.values()) else "degraded",
        uptime_s=uptime,
        version=os.environ.get("APP_VERSION", "1.0.0"),
        checks=checks,
    )


@router.get("/metrics")
async def metrics(req: Request) -> dict:
    """
    Basic Prometheus-compatible metrics endpoint.
    For production use the prometheus-fastapi-instrumentator library.
    """
    return {
        "uptime_seconds": round(time.time() - req.app.state.start_time, 1),
        "requests_total": getattr(req.app.state, "requests_total", 0),
        "requests_errored": getattr(req.app.state, "requests_errored", 0),
        "tokens_total": getattr(req.app.state, "tokens_total", 0),
    }
