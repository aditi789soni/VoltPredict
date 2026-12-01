"""SQLite database and SQLAlchemy audit logging layer for VoltPredict.

Stores an auditable record of every forecast served by the microservice:
- prediction ID (UUID)
- request timestamp (UTC)
- forecast values (JSON-serialized hourly forecast list)
- prediction latency (milliseconds)
- peak predicted load (MW)
- configurable risk classification (NORMAL / ELEVATED / CRITICAL)
- active risk thresholds at the time of prediction
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine, desc, func, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

LOGGER = logging.getLogger("voltpredict.db")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "voltpredict.db"
DEFAULT_DATABASE_URL = f"sqlite:///{DEFAULT_DB_PATH.as_posix()}"


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for VoltPredict ORM models."""


class PredictionLog(Base):
    """Audit log table capturing every electricity load prediction request."""

    __tablename__ = "prediction_logs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    endpoint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    request_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
        default=lambda: datetime.now(timezone.utc),
    )
    last_observation_timestamp: Mapped[str] = mapped_column(String(64), nullable=False)
    horizon_hours: Mapped[int] = mapped_column(Integer, nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    forecast_values_json: Mapped[str] = mapped_column(Text, nullable=False)
    prediction_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    peak_predicted_load_mw: Mapped[float] = mapped_column(Float, nullable=False)
    risk_category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    elevated_threshold_mw: Mapped[float] = mapped_column(Float, nullable=False)
    critical_threshold_mw: Mapped[float] = mapped_column(Float, nullable=False)

    def get_forecast_values(self) -> list[dict[str, Any]]:
        """Deserialize stored JSON forecast list into Python dictionaries."""
        return json.loads(self.forecast_values_json)

    def format_request_timestamp_utc(self) -> str:
        """Return request_timestamp formatted cleanly as UTC ISO-8601 with trailing Z."""
        ts = self.request_timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)
        return ts.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Create parent directories automatically when using a file-backed SQLite URL."""
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        return
    raw_path = database_url[len(prefix) :]
    if not raw_path or raw_path == ":memory:" or raw_path.startswith("file:"):
        return
    db_file = Path(raw_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str = DEFAULT_DATABASE_URL) -> Engine:
    """Create a SQLAlchemy engine configured cleanly for SQLite (or other SQL backends)."""
    _ensure_sqlite_parent_dir(database_url)
    connect_args: dict[str, Any] = {}
    if database_url.startswith("sqlite"):
        # FastAPI handles requests across worker threads; SQLite requires check_same_thread=False
        connect_args["check_same_thread"] = False

    engine = create_engine(
        database_url,
        connect_args=connect_args,
        future=True,
    )
    LOGGER.info("Initialized SQLAlchemy engine for %s", database_url)
    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a reusable SQLAlchemy session factory bound to ``engine``."""
    return sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


def init_db(engine: Engine) -> None:
    """Create all database tables if they do not already exist."""
    Base.metadata.create_all(bind=engine)
    LOGGER.info("Verified database schema (tables: %s).", list(Base.metadata.tables.keys()))


def check_db_health(engine: Engine) -> bool:
    """Run a lightweight ``SELECT 1`` probe to verify database connectivity."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:  # pragma: no cover - defensive health guard
        LOGGER.error("Database health check failed: %s", exc)
        return False


def save_prediction_log(
    session: Session,
    *,
    prediction_id: str,
    endpoint: str,
    request_timestamp: datetime,
    last_observation_timestamp: str,
    horizon_hours: int,
    model_name: str,
    forecast_values: list[dict[str, Any]],
    prediction_latency_ms: float,
    peak_predicted_load_mw: float,
    risk_category: str,
    elevated_threshold_mw: float,
    critical_threshold_mw: float,
) -> PredictionLog:
    """Persist a single prediction audit record into SQLite."""
    record = PredictionLog(
        id=prediction_id,
        endpoint=endpoint,
        request_timestamp=request_timestamp,
        last_observation_timestamp=last_observation_timestamp,
        horizon_hours=horizon_hours,
        model_name=model_name,
        forecast_values_json=json.dumps(forecast_values),
        prediction_latency_ms=round(float(prediction_latency_ms), 3),
        peak_predicted_load_mw=round(float(peak_predicted_load_mw), 3),
        risk_category=risk_category,
        elevated_threshold_mw=round(float(elevated_threshold_mw), 3),
        critical_threshold_mw=round(float(critical_threshold_mw), 3),
    )
    session.add(record)
    session.commit()
    session.refresh(record)
    return record


def get_prediction_history(
    session: Session,
    *,
    limit: int = 20,
    offset: int = 0,
    risk_category: str | None = None,
) -> tuple[list[PredictionLog], int]:
    """Fetch paginated prediction audit logs ordered newest-first."""
    base_stmt = select(PredictionLog)
    count_stmt = select(func.count()).select_from(PredictionLog)

    if risk_category is not None:
        base_stmt = base_stmt.where(PredictionLog.risk_category == risk_category)
        count_stmt = count_stmt.where(PredictionLog.risk_category == risk_category)

    total_count = int(session.scalar(count_stmt) or 0)
    rows = list(
        session.scalars(
            base_stmt.order_by(desc(PredictionLog.request_timestamp), desc(PredictionLog.id))
            .offset(offset)
            .limit(limit)
        ).all()
    )
    return rows, total_count


def get_audit_summary_stats(session: Session) -> dict[str, Any]:
    """Compute lightweight live telemetry statistics from the prediction audit table."""
    total_count = int(session.scalar(select(func.count()).select_from(PredictionLog)) or 0)
    avg_latency = session.scalar(select(func.avg(PredictionLog.prediction_latency_ms)))

    category_rows = session.execute(
        select(PredictionLog.risk_category, func.count()).group_by(PredictionLog.risk_category)
    ).all()
    counts_by_risk: dict[str, int] = {"NORMAL": 0, "ELEVATED": 0, "CRITICAL": 0}
    for category, count in category_rows:
        counts_by_risk[str(category)] = int(count)

    return {
        "total_predictions_logged": total_count,
        "average_latency_ms": round(float(avg_latency), 3) if avg_latency is not None else None,
        "risk_category_counts": counts_by_risk,
    }
