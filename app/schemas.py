"""Pydantic request and response schemas for the VoltPredict REST API.

Validates all incoming forecast payloads before they ever reach the ML model:
- Rejects negative, zero, non-finite (NaN/Inf), boolean, or non-numeric electricity loads.
- Requires at least 168 consecutive hourly readings so lag_1h, lag_24h, lag_168h,
  and 24-hour rolling features match training exactly.
- Rejects malformed timestamps and caps payload length for safety.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.features import MIN_HISTORY_HOURS

MAX_HISTORY_HOURS = 8760  # Up to 1 full year of hourly history per request

RISK_DISCLAIMER = (
    "Risk categories (NORMAL, ELEVATED, CRITICAL) are configurable bands based on "
    "historical electricity demand levels and do NOT represent real-time grid capacity "
    "or physical grid overload detection."
)


class RiskCategory(str, Enum):
    """Configurable demand risk levels relative to historical load thresholds."""

    NORMAL = "NORMAL"
    ELEVATED = "ELEVATED"
    CRITICAL = "CRITICAL"


class ForecastRequest(BaseModel):
    """Input payload for 1-hour (``POST /predict``) and 24-hour (``POST /predict/24h``) forecasts."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "last_timestamp": "2020-09-30T23:00:00Z",
                "recent_loads_mw": [50000.0 + (i % 24) * 450.0 for i in range(MIN_HISTORY_HOURS)],
            }
        },
    )

    last_timestamp: str = Field(
        ...,
        description=(
            "UTC ISO-8601 timestamp of the most recent known hourly reading "
            "(the final item in recent_loads_mw), e.g. '2020-09-30T23:00:00Z'."
        ),
    )
    recent_loads_mw: list[float] = Field(
        ...,
        description=(
            f"Chronologically ordered list (oldest -> most recent) of at least "
            f"{MIN_HISTORY_HOURS} consecutive hourly electricity load readings in megawatts (MW). "
            f"All values must be finite and strictly positive (> 0)."
        ),
    )

    @field_validator("last_timestamp", mode="before")
    @classmethod
    def validate_last_timestamp(cls, value: Any) -> str:
        """Ensure last_timestamp is a valid ISO-8601 timestamp string and normalize to UTC."""
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                "last_timestamp must be a non-empty ISO-8601 timestamp string "
                "(for example, '2020-09-30T23:00:00Z')."
            )
        raw = value.strip()
        # Reject pure numeric strings like "12345" that pandas might treat as epoch ticks
        if raw.lstrip("+-").isdigit():
            raise ValueError(
                f"Malformed timestamp '{raw}'. Provide an ISO-8601 timestamp such as '2020-09-30T23:00:00Z'."
            )
        try:
            ts = pd.Timestamp(raw)
        except Exception as exc:
            raise ValueError(
                f"Malformed timestamp '{raw}'. Expected ISO-8601 format like '2020-09-30T23:00:00Z'."
            ) from exc

        if pd.isna(ts):
            raise ValueError(
                f"Malformed timestamp '{raw}'. Expected ISO-8601 format like '2020-09-30T23:00:00Z'."
            )

        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")

        return ts.strftime("%Y-%m-%dT%H:%M:%SZ")

    @field_validator("recent_loads_mw", mode="before")
    @classmethod
    def validate_recent_loads(cls, value: Any) -> list[float]:
        """Reject non-lists, short histories, booleans, non-numeric, non-finite, or <= 0 values."""
        if not isinstance(value, list):
            raise ValueError("recent_loads_mw must be a JSON list of positive hourly load numbers.")

        if len(value) < MIN_HISTORY_HOURS:
            raise ValueError(
                f"At least {MIN_HISTORY_HOURS} consecutive hourly load readings are required "
                f"(7 full days to compute lag_168h); received {len(value)}."
            )

        if len(value) > MAX_HISTORY_HOURS:
            raise ValueError(
                f"recent_loads_mw accepts at most {MAX_HISTORY_HOURS} hourly readings per request; "
                f"received {len(value)}."
            )

        cleaned: list[float] = []
        for idx, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(
                    f"Invalid electricity load at index {idx}: expected a positive number, got {item!r}."
                )
            num = float(item)
            if not math.isfinite(num):
                raise ValueError(
                    f"Invalid electricity load at index {idx}: value must be finite (not NaN or Inf)."
                )
            if num <= 0.0:
                raise ValueError(
                    f"Invalid electricity load at index {idx}: demand must be strictly positive (> 0 MW), "
                    f"got {num}."
                )
            cleaned.append(num)

        return cleaned


class RiskThresholds(BaseModel):
    """Active risk classification thresholds and honesty disclaimer."""

    elevated_mw: float = Field(..., description="Load at or above this MW value is classified as ELEVATED.")
    critical_mw: float = Field(..., description="Load at or above this MW value is classified as CRITICAL.")
    basis: str = Field(..., description="How these thresholds were configured or derived.")
    disclaimer: str = Field(default=RISK_DISCLAIMER)


class HourlyForecastPoint(BaseModel):
    """Single hourly forecast point."""

    step_ahead_hours: int = Field(..., ge=1, description="Hours ahead from last_timestamp (1..24).")
    timestamp: str = Field(..., description="Forecast target UTC timestamp (ISO-8601).")
    predicted_load_mw: float = Field(..., gt=0, description="Predicted electricity demand in MW.")
    risk_category: RiskCategory = Field(..., description="Demand risk band for this hour.")


class SinglePredictionResponse(BaseModel):
    """Response schema for ``POST /predict`` (next 1 hour)."""

    prediction_id: str
    request_timestamp: str
    model_name: str
    target_timestamp: str
    predicted_load_mw: float
    peak_predicted_load_mw: float
    risk_category: RiskCategory
    risk_thresholds: RiskThresholds
    prediction_latency_ms: float


class Forecast24hResponse(BaseModel):
    """Response schema for ``POST /predict/24h`` (recursive 24-hour forecast)."""

    prediction_id: str
    request_timestamp: str
    model_name: str
    horizon_hours: int
    forecasts: list[HourlyForecastPoint]
    peak_predicted_load_mw: float
    peak_timestamp: str
    average_predicted_load_mw: float
    risk_category: RiskCategory
    risk_thresholds: RiskThresholds
    prediction_latency_ms: float


class HealthResponse(BaseModel):
    """Response schema for ``GET /health``."""

    status: str
    service: str
    model_loaded: bool
    model_name: str | None = None
    min_history_hours: int = MIN_HISTORY_HOURS
    database_connected: bool
    risk_thresholds: RiskThresholds | None = None
    timestamp_utc: str


class ServiceTelemetry(BaseModel):
    """Live audit telemetry computed from the SQLite prediction log."""

    total_predictions_logged: int
    average_latency_ms: float | None = None
    risk_category_counts: dict[str, int]


class MetricsResponse(BaseModel):
    """Response schema for ``GET /metrics`` combining ML benchmarks and live telemetry."""

    best_model: str
    trained_at_utc: str
    split_strategy: str
    min_history_hours: int
    feature_columns: list[str]
    splits: dict[str, Any]
    validation_metrics: dict[str, Any]
    test_1step_metrics: dict[str, Any]
    test_recursive_24h_metrics: dict[str, Any]
    best_model_test_summary: dict[str, Any]
    train_load_stats: dict[str, float]
    risk_thresholds: RiskThresholds
    service_telemetry: ServiceTelemetry


class PredictionHistoryItem(BaseModel):
    """Single logged prediction retrieved from SQLite audit history."""

    prediction_id: str
    endpoint: str
    request_timestamp: str
    last_observation_timestamp: str
    horizon_hours: int
    model_name: str
    forecast_values: list[HourlyForecastPoint]
    prediction_latency_ms: float
    peak_predicted_load_mw: float
    risk_category: RiskCategory
    elevated_threshold_mw: float
    critical_threshold_mw: float


class PredictionHistoryResponse(BaseModel):
    """Paginated response schema for ``GET /predictions/history``."""

    total_count: int
    returned_count: int
    limit: int
    offset: int
    risk_filter: RiskCategory | None = None
    items: list[PredictionHistoryItem]
