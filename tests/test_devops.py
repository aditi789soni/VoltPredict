"""Automated tests verifying Phase 4 Docker, Docker Compose, Kubernetes, CI, and env-var configs."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.service import ServiceSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dockerfile_contains_security_healthcheck_and_runtime_essentials() -> None:
    """Dockerfile should install OpenMP for LightGBM, run non-root, expose 8000, and define HEALTHCHECK."""
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert "FROM python:3.14-slim" in dockerfile
    assert "libgomp1" in dockerfile
    assert "COPY requirements.txt" in dockerfile
    assert "COPY src/" in dockerfile
    assert "COPY app/" in dockerfile
    assert "COPY artifacts/" in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert "EXPOSE 8000" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "/health" in dockerfile
    assert 'CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]' in dockerfile


def test_dockerignore_excludes_local_venv_raw_data_and_local_databases() -> None:
    """Ensure .dockerignore keeps large raw datasets, virtualenvs, and local SQLite files out of images."""
    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")

    for required_pattern in (".venv/", "data/raw/", "*.db", ".git/", "__pycache__/"):
        assert required_pattern in dockerignore


def test_docker_compose_configures_build_port_env_and_persistent_volume() -> None:
    """docker-compose.yml must support `docker compose up --build` with a named SQLite volume."""
    compose = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    assert "voltpredict-api:" in compose
    assert '"8000:8000"' in compose
    assert "VOLTPREDICT_DATABASE_URL: sqlite:////app/data/db/voltpredict.db" in compose
    assert "voltpredict_sqlite_data:/app/data/db" in compose
    assert "voltpredict_sqlite_data:" in compose
    assert "healthcheck:" in compose


def test_kubernetes_manifests_include_replicas_probes_resources_and_matching_service() -> None:
    """Kubernetes Deployment and Service must define replicas, probes, limits, and matching selectors."""
    deployment = (PROJECT_ROOT / "k8s" / "deployment.yaml").read_text(encoding="utf-8")
    service = (PROJECT_ROOT / "k8s" / "service.yaml").read_text(encoding="utf-8")

    # Deployment essentials
    assert "kind: Deployment" in deployment
    assert "replicas: 2" in deployment
    assert "containerPort: 8000" in deployment
    assert "readinessProbe:" in deployment
    assert "livenessProbe:" in deployment
    assert "path: /health" in deployment
    assert "requests:" in deployment
    assert "limits:" in deployment
    assert "runAsNonRoot: true" in deployment
    assert "runAsUser: 10001" in deployment
    assert "app: voltpredict-api" in deployment

    # Service essentials & matching selector
    assert "kind: Service" in service
    assert "type: ClusterIP" in service
    assert "app: voltpredict-api" in service
    assert "port: 80" in service
    assert "targetPort: http" in service


def test_github_actions_ci_runs_pytest_and_docker_check_on_push_and_pr() -> None:
    """CI workflow must trigger on push and pull_request, install deps, run pytest, and verify Docker."""
    ci_yml = (PROJECT_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    assert "push:" in ci_yml
    assert "pull_request:" in ci_yml
    assert "pip install -r requirements.txt" in ci_yml
    assert "pytest -v tests/" in ci_yml
    assert "docker compose config --quiet" in ci_yml
    assert "docker build" in ci_yml


def test_service_settings_from_env_parses_docker_and_k8s_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ServiceSettings.from_env() should parse container env vars and treat empty thresholds as None."""
    monkeypatch.setenv("VOLTPREDICT_MODEL_PATH", "/app/artifacts/model.joblib")
    monkeypatch.setenv("VOLTPREDICT_METRICS_PATH", "/app/artifacts/metrics.json")
    monkeypatch.setenv("VOLTPREDICT_DATABASE_URL", "sqlite:////app/data/db/voltpredict.db")
    monkeypatch.setenv("VOLTPREDICT_ELEVATED_THRESHOLD_MW", "")
    monkeypatch.setenv("VOLTPREDICT_CRITICAL_THRESHOLD_MW", "70000.5")

    settings = ServiceSettings.from_env()

    assert settings.model_path == Path("/app/artifacts/model.joblib")
    assert settings.metrics_path == Path("/app/artifacts/metrics.json")
    assert settings.database_url == "sqlite:////app/data/db/voltpredict.db"
    assert settings.elevated_threshold_mw is None
    assert settings.critical_threshold_mw == pytest.approx(70000.5)


def test_readme_documents_architecture_metrics_api_docker_k8s_and_clean_links() -> None:
    """README.md should cover all required portfolio sections and avoid local machine file:// links."""
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")

    assert "file:///" not in readme
    for required_section in (
        "## Problem Statement",
        "## System Architecture",
        "## Data Flow",
        "## Technology Stack",
        "## Dataset Source & Data Quality",
        "## ML Model Comparison & Actual Metrics",
        "## Measured API & Inference Latency Benchmarks",
        "## REST API Documentation & Risk Classification",
        "## Example Requests & Responses",
        "## Local Installation & Usage",
        "## Docker & Docker Compose Deployment",
        "## Kubernetes Configuration",
        "artifacts/forecast_vs_actual.png",
        "docker compose up --build",
        "POST /predict/24h",
        "GET /predictions/history",
    ):
        assert required_section in readme

