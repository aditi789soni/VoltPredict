"""FastAPI REST microservice entrypoint for VoltPredict.

Exposes the electricity grid load forecasting endpoints:
- ``GET  /health``              : Liveness & readiness probe (model + SQLite DB)
- ``POST /predict``             : Next 1-hour electricity demand forecast
- ``POST /predict/24h``         : Genuine recursive 24-hour electricity demand forecast
- ``GET  /metrics``             : Phase 2 model evaluation metrics + live audit telemetry
- ``GET  /predictions/history`` : Paginated SQLite prediction audit log
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Query, Request, status
from fastapi.responses import HTMLResponse, JSONResponse

from app.schemas import (
    Forecast24hResponse,
    ForecastRequest,
    HealthResponse,
    MetricsResponse,
    PredictionHistoryResponse,
    RiskCategory,
    SinglePredictionResponse,
)
from app.service import ForecastService, ServiceSettings

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

LOGGER = logging.getLogger("voltpredict.api")
DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "static" / "dashboard.html"


def get_forecast_service(request: Request) -> ForecastService:
    """FastAPI dependency returning the initialized ForecastService from app state."""
    service: ForecastService | None = getattr(request.app.state, "forecast_service", None)
    if service is None:
        raise RuntimeError("ForecastService is not attached to application state.")
    return service


def create_app(settings: ServiceSettings | None = None) -> FastAPI:
    """Construct and configure the VoltPredict FastAPI microservice."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        service = ForecastService(settings=settings)
        service.startup()
        application.state.forecast_service = service
        try:
            yield
        finally:
            service.shutdown()

    application = FastAPI(
        title="VoltPredict — Renewable Grid Load Forecasting API",
        description=(
            "AI-powered electricity grid load forecasting microservice built with FastAPI, "
            "LightGBM, Pydantic validation, and SQLite audit logging. Predicts hourly "
            "electricity demand (MW) for the next 1 hour or recursively for the next 24 hours."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def log_requests(request: Request, call_next):
        """Log HTTP method, path, response status, and total request latency."""
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        LOGGER.info(
            "HTTP %s %s -> %d (%.2f ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    @application.exception_handler(RuntimeError)
    async def runtime_error_handler(_request: Request, exc: RuntimeError) -> JSONResponse:
        LOGGER.error("Service runtime error: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc)},
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        LOGGER.exception("Unhandled exception while serving request: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error while processing forecast request."},
        )

    @application.get("/", tags=["Info"], summary="Service overview and endpoint directory")
    def root() -> dict[str, object]:
        """Return a simple landing payload pointing callers to interactive docs, dashboard, and endpoints."""
        return {
            "service": "VoltPredict Grid Load Forecasting Microservice",
            "version": "1.0.0",
            "dashboard_url": "/dashboard",
            "docs_url": "/docs",
            "endpoints": {
                "dashboard": "GET /dashboard",
                "health": "GET /health",
                "predict_1h": "POST /predict",
                "predict_24h": "POST /predict/24h",
                "metrics": "GET /metrics",
                "predictions_history": "GET /predictions/history",
            },
        }

    @application.get(
        "/dashboard",
        response_class=HTMLResponse,
        tags=["UI"],
        summary="Interactive Grid Control Room web dashboard",
    )
    def dashboard() -> HTMLResponse:
        """Serve the standalone interactive HTML/CSS/JS Grid Control Room dashboard."""
        if not DASHBOARD_HTML_PATH.exists():
            return HTMLResponse(
                content="<h1>Dashboard asset missing</h1>",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return HTMLResponse(content=DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))

    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Check API, model, and SQLite database health",
    )
    def health_check(service: ForecastService = Depends(get_forecast_service)):
        """Return HTTP 200 when both ML model and SQLite DB are healthy, else HTTP 503."""
        payload, is_healthy = service.get_health()
        if not is_healthy:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(mode="json"),
            )
        return payload

    @application.post(
        "/predict",
        response_model=SinglePredictionResponse,
        tags=["Forecasting"],
        summary="Predict electricity grid load for the next 1 hour",
    )
    def predict_next_hour(
        payload: ForecastRequest,
        service: ForecastService = Depends(get_forecast_service),
    ) -> SinglePredictionResponse:
        """Validate 168+ hours of history, predict the next hour's demand (MW), and log audit trail."""
        return service.predict_next_hour(payload)

    @application.post(
        "/predict/24h",
        response_model=Forecast24hResponse,
        tags=["Forecasting"],
        summary="Generate a genuine recursive 24-hour electricity demand forecast",
    )
    def predict_24h(
        payload: ForecastRequest,
        service: ForecastService = Depends(get_forecast_service),
    ) -> Forecast24hResponse:
        """Predict the next 24 hours step-by-step recursively, classify peak risk, and log audit trail."""
        return service.predict_24h(payload)

    @application.get(
        "/metrics",
        response_model=MetricsResponse,
        tags=["Observability"],
        summary="Get ML model evaluation metrics and live audit telemetry",
    )
    def get_metrics(
        service: ForecastService = Depends(get_forecast_service),
    ) -> MetricsResponse:
        """Return real Phase 2 evaluation benchmarks and live prediction counts/latency."""
        return service.get_metrics()

    @application.get(
        "/predictions/history",
        response_model=PredictionHistoryResponse,
        tags=["Audit"],
        summary="List logged predictions from the SQLite audit database",
    )
    def predictions_history(
        limit: int = Query(default=20, ge=1, le=200, description="Maximum records to return."),
        offset: int = Query(default=0, ge=0, description="Pagination offset."),
        risk_category: RiskCategory | None = Query(
            default=None,
            description="Optional filter by risk category (NORMAL, ELEVATED, CRITICAL).",
        ),
        service: ForecastService = Depends(get_forecast_service),
    ) -> PredictionHistoryResponse:
        """Return recent prediction audit entries ordered newest-first."""
        return service.get_history(limit=limit, offset=offset, risk_category=risk_category)

    return application


# Default ASGI application instance used by `uvicorn app.main:app`
app = create_app()
