"""Automated tests for VoltPredict Phase 3 FastAPI microservice, validation, and SQLite audit DB."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.db import (
    check_db_health,
    create_db_engine,
    create_session_factory,
    get_audit_summary_stats,
    get_prediction_history,
    init_db,
    save_prediction_log,
)
from app.main import create_app
from app.schemas import ForecastRequest, RiskCategory
from app.service import (
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    ForecastService,
    ServiceSettings,
    classify_load_risk,
)
from src.features import MIN_HISTORY_HOURS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "grid_load_clean.csv"


def _load_real_sample_payload() -> dict[str, object]:
    """Build a genuine 168-hour request payload from the real OPSD cleaned dataset."""
    df = pd.read_csv(CLEAN_DATA_PATH)
    tail = df.tail(MIN_HISTORY_HOURS)
    return {
        "last_timestamp": str(tail["timestamp"].iloc[-1]),
        "recent_loads_mw": [float(v) for v in tail["load_mw"].to_list()],
    }


def _make_uniform_payload(load_mw: float, last_timestamp: str = "2020-09-30T23:00:00Z") -> dict[str, object]:
    """Create a valid 168-hour payload centered around a given demand level."""
    return {
        "last_timestamp": last_timestamp,
        "recent_loads_mw": [float(load_mw) for _ in range(MIN_HISTORY_HOURS)],
    }


def _build_isolated_settings(
    tmp_path: Path,
    *,
    elevated_threshold_mw: float | None = None,
    critical_threshold_mw: float | None = None,
) -> ServiceSettings:
    """Create ServiceSettings pointing to an isolated temporary SQLite database."""
    db_path = tmp_path / "test_voltpredict.db"
    return ServiceSettings(
        model_path=DEFAULT_MODEL_PATH,
        metrics_path=DEFAULT_METRICS_PATH,
        database_url=f"sqlite:///{db_path.as_posix()}",
        elevated_threshold_mw=elevated_threshold_mw,
        critical_threshold_mw=critical_threshold_mw,
    )


def test_root_and_health_endpoint(tmp_path: Path) -> None:
    """GET / and GET /health should confirm model is loaded, DB is connected, and disclaimer is present."""
    app = create_app(settings=_build_isolated_settings(tmp_path))

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["endpoints"]["predict_24h"] == "POST /predict/24h"
        assert root_resp.json()["dashboard_url"] == "/dashboard"

        dash_resp = client.get("/dashboard")
        assert dash_resp.status_code == 200
        assert "text/html" in dash_resp.headers["content-type"]
        assert "VoltPredict Grid Control Room" in dash_resp.text
        assert "/predict/24h" in dash_resp.text

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        body = health_resp.json()

        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["model_name"] == "lightgbm_regressor"
        assert body["database_connected"] is True
        assert body["min_history_hours"] == MIN_HISTORY_HOURS
        assert body["risk_thresholds"]["elevated_mw"] < body["risk_thresholds"]["critical_mw"]
        assert "not represent real-time grid capacity" in body["risk_thresholds"]["disclaimer"].lower()


def test_predict_single_hour_success_and_audit_logging(tmp_path: Path) -> None:
    """POST /predict should return a valid 1-hour forecast and persist it in SQLite."""
    app = create_app(settings=_build_isolated_settings(tmp_path))
    payload = _load_real_sample_payload()

    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()

        assert data["prediction_id"]
        assert data["model_name"] == "lightgbm_regressor"
        expected_target = (
            pd.Timestamp(str(payload["last_timestamp"])) + pd.Timedelta(hours=1)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        assert data["target_timestamp"] == expected_target
        assert data["predicted_load_mw"] > 0
        assert data["peak_predicted_load_mw"] == data["predicted_load_mw"]
        assert data["risk_category"] in {"NORMAL", "ELEVATED", "CRITICAL"}
        assert data["prediction_latency_ms"] >= 0

        # Confirm the prediction was audited in SQLite and returned via /predictions/history
        hist_resp = client.get("/predictions/history")
        assert hist_resp.status_code == 200
        hist = hist_resp.json()
        assert hist["total_count"] == 1
        assert hist["returned_count"] == 1

        logged = hist["items"][0]
        assert logged["prediction_id"] == data["prediction_id"]
        assert logged["endpoint"] == "/predict"
        assert logged["horizon_hours"] == 1
        assert len(logged["forecast_values"]) == 1
        assert logged["forecast_values"][0]["predicted_load_mw"] == data["predicted_load_mw"]
        assert logged["peak_predicted_load_mw"] == data["peak_predicted_load_mw"]
        assert logged["risk_category"] == data["risk_category"]


def test_predict_24h_recursive_success_and_peak_audit(tmp_path: Path) -> None:
    """POST /predict/24h should return 24 hourly recursive steps with accurate peak & audit log."""
    app = create_app(settings=_build_isolated_settings(tmp_path))
    payload = _load_real_sample_payload()

    with TestClient(app) as client:
        resp = client.post("/predict/24h", json=payload)
        assert resp.status_code == 200
        data = resp.json()

        assert data["horizon_hours"] == 24
        assert len(data["forecasts"]) == 24
        assert data["model_name"] == "lightgbm_regressor"
        assert data["prediction_latency_ms"] >= 0

        # Verify strict +1h timestamp spacing from +1h through +24h
        base_ts = pd.Timestamp(str(payload["last_timestamp"]))
        for step_idx, pt in enumerate(data["forecasts"], start=1):
            assert pt["step_ahead_hours"] == step_idx
            expected_ts = (base_ts + pd.Timedelta(hours=step_idx)).strftime("%Y-%m-%dT%H:%M:%SZ")
            assert pt["timestamp"] == expected_ts
            assert pt["predicted_load_mw"] > 0
            assert pt["risk_category"] in {"NORMAL", "ELEVATED", "CRITICAL"}

        loads = [pt["predicted_load_mw"] for pt in data["forecasts"]]
        assert data["peak_predicted_load_mw"] == pytest.approx(max(loads))
        assert data["average_predicted_load_mw"] == pytest.approx(sum(loads) / 24.0, abs=1e-2)

        peak_entries = [pt for pt in data["forecasts"] if pt["predicted_load_mw"] == data["peak_predicted_load_mw"]]
        assert data["peak_timestamp"] == peak_entries[0]["timestamp"]

        # Verify all 24 forecast values were stored in SQLite
        hist = client.get("/predictions/history").json()
        assert hist["total_count"] == 1
        logged = hist["items"][0]
        assert logged["prediction_id"] == data["prediction_id"]
        assert logged["endpoint"] == "/predict/24h"
        assert logged["horizon_hours"] == 24
        assert len(logged["forecast_values"]) == 24
        assert logged["peak_predicted_load_mw"] == data["peak_predicted_load_mw"]


def test_metrics_endpoint_matches_phase2_artifacts_and_tracks_telemetry(tmp_path: Path) -> None:
    """GET /metrics should serve exact Phase 2 metrics and live prediction counts."""
    expected_disk_metrics = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    app = create_app(settings=_build_isolated_settings(tmp_path))
    payload = _load_real_sample_payload()

    with TestClient(app) as client:
        before = client.get("/metrics")
        assert before.status_code == 200
        before_json = before.json()

        assert before_json["best_model"] == expected_disk_metrics["best_model"]
        assert before_json["validation_metrics"] == expected_disk_metrics["validation_metrics"]
        assert before_json["test_1step_metrics"] == expected_disk_metrics["test_1step_metrics"]
        assert before_json["test_recursive_24h_metrics"] == expected_disk_metrics["test_recursive_24h_metrics"]
        assert before_json["service_telemetry"]["total_predictions_logged"] == 0
        assert before_json["service_telemetry"]["average_latency_ms"] is None

        # Run two forecasts and confirm telemetry updates cleanly
        assert client.post("/predict", json=payload).status_code == 200
        assert client.post("/predict/24h", json=payload).status_code == 200

        after = client.get("/metrics").json()
        assert after["service_telemetry"]["total_predictions_logged"] == 2
        assert after["service_telemetry"]["average_latency_ms"] >= 0
        assert sum(after["service_telemetry"]["risk_category_counts"].values()) == 2


def test_configurable_risk_classification_and_history_filtering(tmp_path: Path) -> None:
    """Risk categories should follow configured thresholds and support history filtering & pagination."""
    # Direct unit checks on boundary values
    assert classify_load_risk(49999.9, 50000.0, 60000.0) == RiskCategory.NORMAL
    assert classify_load_risk(50000.0, 50000.0, 60000.0) == RiskCategory.ELEVATED
    assert classify_load_risk(59999.9, 50000.0, 60000.0) == RiskCategory.ELEVATED
    assert classify_load_risk(60000.0, 50000.0, 60000.0) == RiskCategory.CRITICAL

    with pytest.raises(ValueError, match="strictly less"):
        classify_load_risk(55000.0, 60000.0, 60000.0)

    # Integration test with custom configurable thresholds
    settings = _build_isolated_settings(
        tmp_path,
        elevated_threshold_mw=52000.0,
        critical_threshold_mw=65000.0,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        # Low demand -> NORMAL
        r_normal = client.post("/predict", json=_make_uniform_payload(38000.0)).json()
        # Medium-high demand -> ELEVATED
        r_elevated = client.post("/predict", json=_make_uniform_payload(58000.0)).json()
        # High demand -> CRITICAL
        r_critical = client.post("/predict", json=_make_uniform_payload(73000.0)).json()

        assert r_normal["risk_category"] == "NORMAL"
        assert r_elevated["risk_category"] == "ELEVATED"
        assert r_critical["risk_category"] == "CRITICAL"
        assert r_critical["risk_thresholds"]["elevated_mw"] == 52000.0
        assert r_critical["risk_thresholds"]["critical_mw"] == 65000.0

        # Newest-first ordering & pagination
        page1 = client.get("/predictions/history?limit=2&offset=0").json()
        assert page1["total_count"] == 3
        assert page1["returned_count"] == 2
        assert page1["items"][0]["prediction_id"] == r_critical["prediction_id"]
        assert page1["items"][1]["prediction_id"] == r_elevated["prediction_id"]

        page2 = client.get("/predictions/history?limit=2&offset=2").json()
        assert page2["returned_count"] == 1
        assert page2["items"][0]["prediction_id"] == r_normal["prediction_id"]

        # Risk filter
        crit_only = client.get("/predictions/history?risk_category=CRITICAL").json()
        assert crit_only["total_count"] == 1
        assert crit_only["items"][0]["prediction_id"] == r_critical["prediction_id"]


@pytest.mark.parametrize(
    "bad_value,expected_fragment",
    [
        (-1500.0, "positive"),
        (0.0, "positive"),
        ("corrupted", "positive number"),
        (True, "positive number"),
    ],
)
def test_api_rejects_invalid_load_values(
    tmp_path: Path,
    bad_value: object,
    expected_fragment: str,
) -> None:
    """Negative, zero, string, and boolean demand readings must return HTTP 422 without logging."""
    app = create_app(settings=_build_isolated_settings(tmp_path))
    loads: list[object] = [50000.0] * MIN_HISTORY_HOURS
    loads[42] = bad_value
    payload = {"last_timestamp": "2020-09-30T23:00:00Z", "recent_loads_mw": loads}

    with TestClient(app) as client:
        for endpoint in ("/predict", "/predict/24h"):
            resp = client.post(endpoint, json=payload)
            assert resp.status_code == 422
            assert expected_fragment in resp.text.lower()

        # Invalid requests must never pollute the audit log
        hist = client.get("/predictions/history").json()
        assert hist["total_count"] == 0


def test_schema_rejects_non_finite_values() -> None:
    """NaN and Infinity demand values must be rejected by Pydantic validation."""
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        loads = [50000.0] * MIN_HISTORY_HOURS
        loads[10] = bad_num
        with pytest.raises(ValidationError, match="finite"):
            ForecastRequest(last_timestamp="2020-09-30T23:00:00Z", recent_loads_mw=loads)


def test_api_rejects_short_history_malformed_timestamps_and_extra_fields(tmp_path: Path) -> None:
    """Short histories, malformed timestamps, missing fields, and unknown keys must return HTTP 422."""
    app = create_app(settings=_build_isolated_settings(tmp_path))

    with TestClient(app) as client:
        # Too few hourly readings (< 168)
        short_resp = client.post(
            "/predict",
            json={"last_timestamp": "2020-09-30T23:00:00Z", "recent_loads_mw": [50000.0] * 24},
        )
        assert short_resp.status_code == 422
        assert "168" in short_resp.text

        # Malformed timestamps
        for bad_ts in ("not-a-timestamp", "", "123456"):
            ts_resp = client.post(
                "/predict/24h",
                json={"last_timestamp": bad_ts, "recent_loads_mw": [50000.0] * MIN_HISTORY_HOURS},
            )
            assert ts_resp.status_code == 422

        # Missing required field
        missing_resp = client.post("/predict", json={"last_timestamp": "2020-09-30T23:00:00Z"})
        assert missing_resp.status_code == 422

        # Unexpected extra field (extra="forbid")
        extra_resp = client.post(
            "/predict",
            json={
                "last_timestamp": "2020-09-30T23:00:00Z",
                "recent_loads_mw": [50000.0] * MIN_HISTORY_HOURS,
                "unexpected_key": 123,
            },
        )
        assert extra_resp.status_code == 422


def test_database_crud_and_persistence_across_restart(tmp_path: Path) -> None:
    """SQLite audit records must survive engine disposal and reconnect cleanly."""
    db_file = tmp_path / "nested" / "audit.db"
    db_url = f"sqlite:///{db_file.as_posix()}"

    engine_1 = create_db_engine(db_url)
    init_db(engine_1)
    assert check_db_health(engine_1) is True
    session_factory_1 = create_session_factory(engine_1)

    with session_factory_1() as session:
        saved = save_prediction_log(
            session,
            prediction_id="pred-persist-001",
            endpoint="/predict/24h",
            request_timestamp=datetime(2026, 11, 30, 19, 0, 0, tzinfo=timezone.utc),
            last_observation_timestamp="2020-09-30T23:00:00Z",
            horizon_hours=24,
            model_name="lightgbm_regressor",
            forecast_values=[
                {
                    "step_ahead_hours": 1,
                    "timestamp": "2020-10-01T00:00:00Z",
                    "predicted_load_mw": 66500.0,
                    "risk_category": "ELEVATED",
                }
            ],
            prediction_latency_ms=14.25,
            peak_predicted_load_mw=66500.0,
            risk_category="ELEVATED",
            elevated_threshold_mw=64862.75,
            critical_threshold_mw=69066.90,
        )
        assert saved.id == "pred-persist-001"
    engine_1.dispose()

    # Re-open a brand new SQLAlchemy engine against the same SQLite file
    engine_2 = create_db_engine(db_url)
    session_factory_2 = create_session_factory(engine_2)
    with session_factory_2() as session:
        rows, total = get_prediction_history(session, limit=10, offset=0)
        assert total == 1
        assert rows[0].id == "pred-persist-001"
        assert rows[0].peak_predicted_load_mw == pytest.approx(66500.0)
        assert rows[0].risk_category == "ELEVATED"
        assert rows[0].get_forecast_values()[0]["predicted_load_mw"] == pytest.approx(66500.0)

        stats = get_audit_summary_stats(session)
        assert stats["total_predictions_logged"] == 1
        assert stats["average_latency_ms"] == pytest.approx(14.25)
        assert stats["risk_category_counts"]["ELEVATED"] == 1
    engine_2.dispose()


def test_service_startup_validates_missing_model_and_bad_thresholds(tmp_path: Path) -> None:
    """Service startup should fail loudly when model file is missing or thresholds are inverted."""
    missing_model_settings = ServiceSettings(
        model_path=tmp_path / "missing_model.joblib",
        metrics_path=DEFAULT_METRICS_PATH,
        database_url=f"sqlite:///{(tmp_path / 'a.db').as_posix()}",
    )
    svc_missing = ForecastService(settings=missing_model_settings)
    try:
        with pytest.raises(FileNotFoundError, match="Trained model artifact"):
            svc_missing.startup()
    finally:
        svc_missing.shutdown()

    bad_threshold_settings = _build_isolated_settings(
        tmp_path,
        elevated_threshold_mw=75000.0,
        critical_threshold_mw=65000.0,
    )
    svc_bad_thresh = ForecastService(settings=bad_threshold_settings)
    try:
        with pytest.raises(ValueError, match="Invalid risk thresholds"):
            svc_bad_thresh.startup()
    finally:
        svc_bad_thresh.shutdown()


def test_async_httpx_client_against_asgi_app(tmp_path: Path) -> None:
    """Verify async HTTPX calls work cleanly against the ASGI application."""
    app = create_app(settings=_build_isolated_settings(tmp_path))
    payload = _load_real_sample_payload()

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                health = await client.get("/health")
                assert health.status_code == 200
                assert health.json()["status"] == "ok"

                pred = await client.post("/predict", json=payload)
                assert pred.status_code == 200
                assert pred.json()["predicted_load_mw"] > 0

    asyncio.run(_run())
