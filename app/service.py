"""Core forecasting service, risk classification, and audit orchestration for VoltPredict.

Bridges the Phase 2 ML artifacts (``artifacts/model.joblib`` and ``artifacts/metrics.json``),
the shared leakage-free inference engine (``src/features.py``), and the SQLite audit
database (``app/db.py``).
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.db import (
    DEFAULT_DATABASE_URL,
    check_db_health,
    create_db_engine,
    create_session_factory,
    get_audit_summary_stats,
    get_prediction_history,
    init_db,
    save_prediction_log,
)
from app.schemas import (
    Forecast24hResponse,
    ForecastRequest,
    HealthResponse,
    HourlyForecastPoint,
    MetricsResponse,
    PredictionHistoryItem,
    PredictionHistoryResponse,
    RiskCategory,
    RiskThresholds,
    ServiceTelemetry,
    SinglePredictionResponse,
)
from src.features import FEATURE_COLUMNS, MIN_HISTORY_HOURS, recursive_forecast

LOGGER = logging.getLogger("voltpredict.service")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "artifacts" / "metrics.json"

# Fallback historical thresholds (Germany OPSD training p75 / p90) if missing from model bundle
FALLBACK_ELEVATED_THRESHOLD_MW = 64862.75
FALLBACK_CRITICAL_THRESHOLD_MW = 69066.90


def _parse_optional_float_env(env_name: str) -> float | None:
    """Parse an optional positive float environment variable cleanly."""
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return None
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {env_name} must be a valid number; got {raw!r}.") from exc
    if value <= 0.0:
        raise ValueError(f"Environment variable {env_name} must be strictly positive; got {value}.")
    return value


@dataclass(frozen=True)
class ServiceSettings:
    """Runtime configuration for the VoltPredict forecasting microservice."""

    model_path: Path = DEFAULT_MODEL_PATH
    metrics_path: Path = DEFAULT_METRICS_PATH
    database_url: str = DEFAULT_DATABASE_URL
    elevated_threshold_mw: float | None = None
    critical_threshold_mw: float | None = None

    @classmethod
    def from_env(cls) -> "ServiceSettings":
        """Build settings from environment variables with clean local defaults."""
        model_path_env = os.getenv("VOLTPREDICT_MODEL_PATH")
        metrics_path_env = os.getenv("VOLTPREDICT_METRICS_PATH")
        database_url_env = os.getenv("VOLTPREDICT_DATABASE_URL")

        return cls(
            model_path=Path(model_path_env) if model_path_env else DEFAULT_MODEL_PATH,
            metrics_path=Path(metrics_path_env) if metrics_path_env else DEFAULT_METRICS_PATH,
            database_url=database_url_env if database_url_env else DEFAULT_DATABASE_URL,
            elevated_threshold_mw=_parse_optional_float_env("VOLTPREDICT_ELEVATED_THRESHOLD_MW"),
            critical_threshold_mw=_parse_optional_float_env("VOLTPREDICT_CRITICAL_THRESHOLD_MW"),
        )


def classify_load_risk(
    load_mw: float,
    elevated_threshold_mw: float,
    critical_threshold_mw: float,
) -> RiskCategory:
    """Classify predicted electricity load into a configurable historical risk band.

    Note: These bands are relative to configured historical load thresholds
    (not physical transmission line or generation capacity limits).
    """
    if elevated_threshold_mw <= 0 or critical_threshold_mw <= 0:
        raise ValueError("Risk thresholds must be strictly positive numbers.")
    if elevated_threshold_mw >= critical_threshold_mw:
        raise ValueError(
            f"elevated_threshold_mw ({elevated_threshold_mw}) must be strictly less than "
            f"critical_threshold_mw ({critical_threshold_mw})."
        )

    if load_mw >= critical_threshold_mw:
        return RiskCategory.CRITICAL
    if load_mw >= elevated_threshold_mw:
        return RiskCategory.ELEVATED
    return RiskCategory.NORMAL


class ForecastService:
    """Stateful service managing ML model artifacts, inference, risk tagging, and audit DB."""

    def __init__(self, settings: ServiceSettings | None = None) -> None:
        self.settings = settings or ServiceSettings.from_env()
        self.engine: Engine | None = None
        self.session_factory: sessionmaker[Session] | None = None
        self.model: Any = None
        self.model_name: str | None = None
        self.min_history_hours: int = MIN_HISTORY_HOURS
        self.train_load_stats: dict[str, float] = {}
        self.metrics_data: dict[str, Any] = {}
        self.risk_thresholds: RiskThresholds | None = None
        self.is_loaded: bool = False

    def startup(self) -> None:
        """Initialize the SQLite audit database and load trained ML artifacts into memory."""
        LOGGER.info("Starting VoltPredict ForecastService ...")

        # 1. Initialize SQLite database & create tables
        self.engine = create_db_engine(self.settings.database_url)
        init_db(self.engine)
        self.session_factory = create_session_factory(self.engine)

        # 2. Load trained model artifact bundle
        model_path = Path(self.settings.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model artifact not found at {model_path}. "
                "Run Phase 2 training first (`python -m src.train`)."
            )

        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict) or "model" not in bundle or "model_name" not in bundle:
            raise ValueError(f"Model artifact at {model_path} has an unexpected format.")

        bundle_features = bundle.get("feature_columns")
        if bundle_features != FEATURE_COLUMNS:
            raise ValueError(
                f"Feature schema mismatch! Model expects {bundle_features}, "
                f"but inference code provides {FEATURE_COLUMNS}."
            )

        self.model = bundle["model"]
        self.model_name = str(bundle["model_name"])
        self.min_history_hours = int(bundle.get("min_history_hours", MIN_HISTORY_HOURS))
        self.train_load_stats = {
            str(k): float(v) for k, v in bundle.get("train_load_stats", {}).items()
        }

        # 3. Resolve configurable risk thresholds (env/settings override or training percentiles)
        custom_elevated = self.settings.elevated_threshold_mw
        custom_critical = self.settings.critical_threshold_mw

        elevated_mw = (
            custom_elevated
            if custom_elevated is not None
            else self.train_load_stats.get("p75_mw", FALLBACK_ELEVATED_THRESHOLD_MW)
        )
        critical_mw = (
            custom_critical
            if custom_critical is not None
            else self.train_load_stats.get("p90_mw", FALLBACK_CRITICAL_THRESHOLD_MW)
        )

        if elevated_mw <= 0 or critical_mw <= 0 or elevated_mw >= critical_mw:
            raise ValueError(
                f"Invalid risk thresholds: elevated_mw ({elevated_mw}) must be > 0 and "
                f"< critical_mw ({critical_mw})."
            )

        if custom_elevated is not None or custom_critical is not None:
            basis = "Custom configured thresholds (override via ServiceSettings or environment variables)"
        else:
            basis = (
                "Historical training load percentiles from Phase 2 "
                "(p75 = ELEVATED, p90 = CRITICAL; configurable via environment variables)"
            )

        self.risk_thresholds = RiskThresholds(
            elevated_mw=round(float(elevated_mw), 2),
            critical_mw=round(float(critical_mw), 2),
            basis=basis,
        )

        # 4. Load real evaluation metrics from Phase 2
        metrics_path = Path(self.settings.metrics_path)
        if not metrics_path.exists():
            raise FileNotFoundError(
                f"Metrics file not found at {metrics_path}. "
                "Run Phase 2 training first (`python -m src.train`)."
            )
        self.metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))

        self.is_loaded = True
        LOGGER.info(
            "VoltPredict ready | model=%s | elevated>=%.2f MW | critical>=%.2f MW",
            self.model_name,
            self.risk_thresholds.elevated_mw,
            self.risk_thresholds.critical_mw,
        )

    def shutdown(self) -> None:
        """Release database connections cleanly on application shutdown."""
        if self.engine is not None:
            self.engine.dispose()
            LOGGER.info("Disposed SQLAlchemy database engine.")
        self.is_loaded = False

    def _ensure_ready(self) -> None:
        """Guard that fails fast if inference is attempted before startup completes."""
        if not self.is_loaded or self.model is None or self.risk_thresholds is None or self.session_factory is None:
            raise RuntimeError("ForecastService is not initialized. Ensure application startup completed.")

    def _run_forecast_and_audit(
        self,
        request: ForecastRequest,
        horizon: int,
        endpoint: str,
    ) -> tuple[str, datetime, list[HourlyForecastPoint], float, str, float, RiskCategory, float]:
        """Run leakage-free forecast, measure latency, classify risk, and persist audit record."""
        self._ensure_ready()
        assert self.risk_thresholds is not None
        assert self.session_factory is not None
        assert self.model_name is not None

        prediction_id = str(uuid.uuid4())
        request_ts = datetime.now(timezone.utc)

        t0 = time.perf_counter()
        forecast_df = recursive_forecast(
            model=self.model,
            history_loads=request.recent_loads_mw,
            last_timestamp=request.last_timestamp,
            horizon=horizon,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        points: list[HourlyForecastPoint] = []
        for idx, row in enumerate(forecast_df.itertuples(index=False), start=1):
            ts_str = pd.Timestamp(row.timestamp).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            load_val = round(float(row.predicted_load_mw), 3)
            point_risk = classify_load_risk(
                load_val,
                elevated_threshold_mw=self.risk_thresholds.elevated_mw,
                critical_threshold_mw=self.risk_thresholds.critical_mw,
            )
            points.append(
                HourlyForecastPoint(
                    step_ahead_hours=idx,
                    timestamp=ts_str,
                    predicted_load_mw=load_val,
                    risk_category=point_risk,
                )
            )

        peak_point = max(points, key=lambda p: p.predicted_load_mw)
        peak_load_mw = peak_point.predicted_load_mw
        peak_timestamp = peak_point.timestamp
        average_load_mw = round(sum(p.predicted_load_mw for p in points) / len(points), 3)
        overall_risk = classify_load_risk(
            peak_load_mw,
            elevated_threshold_mw=self.risk_thresholds.elevated_mw,
            critical_threshold_mw=self.risk_thresholds.critical_mw,
        )

        # Persist full audit record into SQLite
        with self.session_factory() as session:
            save_prediction_log(
                session,
                prediction_id=prediction_id,
                endpoint=endpoint,
                request_timestamp=request_ts,
                last_observation_timestamp=request.last_timestamp,
                horizon_hours=horizon,
                model_name=self.model_name,
                forecast_values=[p.model_dump(mode="json") for p in points],
                prediction_latency_ms=latency_ms,
                peak_predicted_load_mw=peak_load_mw,
                risk_category=overall_risk.value,
                elevated_threshold_mw=self.risk_thresholds.elevated_mw,
                critical_threshold_mw=self.risk_thresholds.critical_mw,
            )

        LOGGER.info(
            "Served %s | id=%s | horizon=%dh | peak=%.2f MW | risk=%s | latency=%.3fms",
            endpoint,
            prediction_id,
            horizon,
            peak_load_mw,
            overall_risk.value,
            latency_ms,
        )
        return (
            prediction_id,
            request_ts,
            points,
            peak_load_mw,
            peak_timestamp,
            average_load_mw,
            overall_risk,
            latency_ms,
        )

    def predict_next_hour(self, request: ForecastRequest) -> SinglePredictionResponse:
        """Forecast electricity demand for the next 1 hour and log to SQLite."""
        (
            prediction_id,
            request_ts,
            points,
            peak_load_mw,
            _,
            _,
            overall_risk,
            latency_ms,
        ) = self._run_forecast_and_audit(request=request, horizon=1, endpoint="/predict")

        assert self.risk_thresholds is not None
        assert self.model_name is not None
        first_point = points[0]

        return SinglePredictionResponse(
            prediction_id=prediction_id,
            request_timestamp=request_ts.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            model_name=self.model_name,
            target_timestamp=first_point.timestamp,
            predicted_load_mw=first_point.predicted_load_mw,
            peak_predicted_load_mw=peak_load_mw,
            risk_category=overall_risk,
            risk_thresholds=self.risk_thresholds,
            prediction_latency_ms=latency_ms,
        )

    def predict_24h(self, request: ForecastRequest) -> Forecast24hResponse:
        """Generate a genuine recursive 24-hour electricity demand forecast and log to SQLite."""
        (
            prediction_id,
            request_ts,
            points,
            peak_load_mw,
            peak_timestamp,
            average_load_mw,
            overall_risk,
            latency_ms,
        ) = self._run_forecast_and_audit(request=request, horizon=24, endpoint="/predict/24h")

        assert self.risk_thresholds is not None
        assert self.model_name is not None

        return Forecast24hResponse(
            prediction_id=prediction_id,
            request_timestamp=request_ts.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            model_name=self.model_name,
            horizon_hours=24,
            forecasts=points,
            peak_predicted_load_mw=peak_load_mw,
            peak_timestamp=peak_timestamp,
            average_predicted_load_mw=average_load_mw,
            risk_category=overall_risk,
            risk_thresholds=self.risk_thresholds,
            prediction_latency_ms=latency_ms,
        )

    def get_health(self) -> tuple[HealthResponse, bool]:
        """Return live model and database health status."""
        db_ok = check_db_health(self.engine) if self.engine is not None else False
        model_ok = self.is_loaded and self.model is not None
        is_healthy = db_ok and model_ok

        response = HealthResponse(
            status="ok" if is_healthy else "degraded",
            service="VoltPredict Grid Load Forecasting Microservice",
            model_loaded=model_ok,
            model_name=self.model_name,
            min_history_hours=self.min_history_hours,
            database_connected=db_ok,
            risk_thresholds=self.risk_thresholds,
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        return response, is_healthy

    def get_metrics(self) -> MetricsResponse:
        """Return Phase 2 model evaluation metrics alongside live SQLite audit telemetry."""
        self._ensure_ready()
        assert self.session_factory is not None
        assert self.risk_thresholds is not None

        with self.session_factory() as session:
            telemetry_dict = get_audit_summary_stats(session)

        return MetricsResponse(
            best_model=str(self.metrics_data["best_model"]),
            trained_at_utc=str(self.metrics_data["trained_at_utc"]),
            split_strategy=str(self.metrics_data["split_strategy"]),
            min_history_hours=int(self.metrics_data["min_history_hours"]),
            feature_columns=list(self.metrics_data["feature_columns"]),
            splits=dict(self.metrics_data["splits"]),
            validation_metrics=dict(self.metrics_data["validation_metrics"]),
            test_1step_metrics=dict(self.metrics_data["test_1step_metrics"]),
            test_recursive_24h_metrics=dict(self.metrics_data["test_recursive_24h_metrics"]),
            best_model_test_summary=dict(self.metrics_data["best_model_test_summary"]),
            train_load_stats=dict(self.metrics_data["train_load_stats"]),
            risk_thresholds=self.risk_thresholds,
            service_telemetry=ServiceTelemetry(**telemetry_dict),
        )

    def get_history(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        risk_category: RiskCategory | None = None,
    ) -> PredictionHistoryResponse:
        """Retrieve paginated prediction audit history from SQLite (newest first)."""
        self._ensure_ready()
        assert self.session_factory is not None

        with self.session_factory() as session:
            rows, total_count = get_prediction_history(
                session,
                limit=limit,
                offset=offset,
                risk_category=risk_category.value if risk_category is not None else None,
            )

        items = [
            PredictionHistoryItem(
                prediction_id=row.id,
                endpoint=row.endpoint,
                request_timestamp=row.format_request_timestamp_utc(),
                last_observation_timestamp=row.last_observation_timestamp,
                horizon_hours=row.horizon_hours,
                model_name=row.model_name,
                forecast_values=[HourlyForecastPoint(**pt) for pt in row.get_forecast_values()],
                prediction_latency_ms=row.prediction_latency_ms,
                peak_predicted_load_mw=row.peak_predicted_load_mw,
                risk_category=RiskCategory(row.risk_category),
                elevated_threshold_mw=row.elevated_threshold_mw,
                critical_threshold_mw=row.critical_threshold_mw,
            )
            for row in rows
        ]

        return PredictionHistoryResponse(
            total_count=total_count,
            returned_count=len(items),
            limit=limit,
            offset=offset,
            risk_filter=risk_category,
            items=items,
        )
