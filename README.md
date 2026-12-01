# VoltPredict — Renewable Grid Load Forecasting Microservice

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32)](https://lightgbm.readthedocs.io/)
[![SQLAlchemy](https://img.shields.io/badge/SQLAlchemy-2.1-D71F00)](https://www.sqlalchemy.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-Manifests-326CE5?logo=kubernetes&logoColor=white)](https://kubernetes.io/)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)

**VoltPredict** is an end-to-end, AI-powered electricity grid load forecasting microservice built with Python, Pandas, LightGBM, FastAPI, Pydantic, SQLAlchemy/SQLite, Pytest, Docker, Kubernetes, and GitHub Actions.

It ingests real historical European power-grid consumption data (5.75 years of hourly readings from Germany's ENTSO-E grid via Open Power System Data), engineers strictly leakage-free time-series features, compares three forecasting models chronologically, and serves genuine 1-hour and recursive 24-hour electricity demand forecasts (MW) through a containerized REST API with persistent SQLite audit logging and an interactive Grid Control Room web dashboard.

---

## Screenshots (Frontend & Backend)

### Frontend — Interactive Grid Control Room Dashboard (`GET /dashboard`)

![VoltPredict Grid Control Room Frontend Dashboard](docs/screenshots/frontend_dashboard.png)

### Backend — FastAPI OpenAPI / Swagger Microservice (`GET /docs`)

![VoltPredict FastAPI Swagger Backend API](docs/screenshots/backend_swagger_api.png)

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [System Architecture](#system-architecture)
3. [Data Flow](#data-flow)
4. [Technology Stack](#technology-stack)
5. [Dataset Source & Data Quality](#dataset-source--data-quality)
6. [Feature Engineering & Leakage Prevention](#feature-engineering--leakage-prevention)
7. [ML Model Comparison & Actual Metrics](#ml-model-comparison--actual-metrics)
8. [Measured API & Inference Latency Benchmarks](#measured-api--inference-latency-benchmarks)
9. [REST API Documentation & Risk Classification](#rest-api-documentation--risk-classification)
10. [Example Requests & Responses](#example-requests--responses)
11. [Local Installation & Usage](#local-installation--usage)
12. [Docker & Docker Compose Deployment](#docker--docker-compose-deployment)
13. [Kubernetes Configuration](#kubernetes-configuration)
14. [CI/CD Pipeline (GitHub Actions)](#cicd-pipeline-github-actions)
15. [Project Structure](#project-structure)
16. [Engineering Honesty, Limitations & Future Work](#engineering-honesty-limitations--future-work)

---

## Problem Statement

Modern electrical grids must balance generation and consumption continuously in real time. As renewable sources such as wind and solar grow as a share of total generation, accurate short-term (1-hour to 24-hour ahead) load forecasting becomes essential for:

- **Unit commitment & dispatch planning:** Scheduling thermal, hydro, and battery reserves ahead of morning and evening demand ramps.
- **Grid reliability & reserve scheduling:** Identifying elevated demand windows early so operators can prepare spinning reserves.
- **Operational auditability:** Tracking every forecast issued by an automated ML service (latency, inputs, peak demand, and demand-band classification) in a queryable audit log.

VoltPredict demonstrates how to take a time-series forecasting problem from raw open grid telemetry all the way to a tested, containerized, CI-verified microservice.

---

## System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                           OFFLINE DATA & ML PIPELINE                        │
│                                                                             │
│  [OPSD Public CSV] ──► src/ingest.py ──► data/processed/grid_load_clean.csv │
│   (50,401 raw rows)    (parse, validate,       (50,400 uniform 1h UTC rows) │
│                         dedupe, clean)                      │               │
│                                                             ▼               │
│                                                    src/features.py          │
│                                           (9 strictly causal lag/rolling/   │
│                                            cyclical features; shared by     │
│                                            both training and live API!)     │
│                                                             │               │
│                                                             ▼               │
│                                                     src/train.py            │
│                                           (70/15/15 chronological split,    │
│                                            Naive vs Ridge vs LightGBM,      │
│                                            recursive 24h untouched test)    │
│                                                             │               │
│                                                             ▼               │
│                    artifacts/model.joblib + metrics.json + forecast plot    │
└─────────────────────────────────────────────────────────────┬───────────────┘
                                                              │ loaded at startup
┌─────────────────────────────────────────────────────────────▼───────────────┐
│                     ONLINE FASTAPI MICROSERVICE (Docker / K8s)              │
│                                                                             │
│  HTTP Client ──► app/main.py (FastAPI REST endpoints + request logging)     │
│                       │                                                     │
│                       ▼                                                     │
│                 app/schemas.py (Pydantic v2: rejects <=0, NaN/Inf, <168h)   │
│                       │                                                     │
│                       ▼                                                     │
│                 app/service.py (reuses src/features.py recursive_forecast,  │
│                                 measures latency, classifies risk bands)    │
│                       │                                                     │
│                       ▼                                                     │
│                 app/db.py (SQLAlchemy 2.x ──► SQLite on Docker Volume)      │
│                                                                             │
│  Endpoints: GET /health | POST /predict | POST /predict/24h                 │
│             GET /metrics | GET /predictions/history                         │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Data Flow

1. **Ingestion (`src/ingest.py`):** Streams the real hourly German electricity load dataset from Open Power System Data (OPSD), validates UTC timestamps, enforces exact 1-hour spacing, checks for negative/zero/non-numeric/non-finite readings, trims leading/trailing NaNs, and writes `data/processed/grid_load_clean.csv`.
2. **Feature Engineering (`src/features.py`):** Computes 9 strictly causal features using only timestamps `<= t - 1h` plus known calendar encodings for `t`. Both batch training (`create_features`) and live API inference (`build_single_step_features` / `recursive_forecast`) call the same code path to eliminate training-serving skew.
3. **Training & Selection (`src/train.py`):** Splits the 50,232 supervised rows chronologically (no random shuffling), fits Naive 24h Persistence, Ridge Regression, and LightGBM Regressor, selects the winner strictly on Validation RMSE, evaluates both 1-step-ahead and genuine recursive 24-hour forecasts on untouched Test data, and persists `artifacts/model.joblib`, `artifacts/metrics.json`, and `artifacts/forecast_vs_actual.png`.
4. **Live Serving & Audit (`app/`):** FastAPI loads the saved model bundle and metrics at startup, validates incoming 168-hour histories with Pydantic, runs 1-hour or recursive 24-hour forecasts, tags configurable historical demand risk categories (`NORMAL`, `ELEVATED`, `CRITICAL`), and logs every forecast with latency and UUID into SQLite via SQLAlchemy.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Language** | Python 3.14 |
| **Data Engineering** | Pandas 3.1, NumPy 2.5, Requests |
| **Machine Learning** | LightGBM 4.7, Scikit-learn 1.9, Joblib 1.6, Matplotlib 3.11 |
| **Backend API** | FastAPI 0.165, Pydantic 2.14, Uvicorn 0.55 |
| **Database & ORM** | SQLite, SQLAlchemy 2.1 |
| **Testing** | Pytest 9.2, HTTPX 0.29 |
| **Containerization & Orchestration** | Docker, Docker Compose (persistent named volume), Kubernetes manifests |
| **CI/CD** | GitHub Actions (`.github/workflows/ci.yml`) |

---

## Dataset Source & Data Quality

- **Source:** [Open Power System Data (OPSD) — Time Series 2020-10-06](https://data.open-power-system-data.org/time_series/2020-10-06/) (DOI: `10.25832/time_series/2020-10-06`)
- **Series:** `DE_load_actual_entsoe_transparency` (actual hourly electricity demand for Germany from ENTSO-E Transparency, in megawatts)
- **Actual Phase 1 Cleaning Report:**

| Data Quality Metric | Observed Value |
|---|---|
| Raw rows loaded | `50,401` |
| Invalid / duplicate / off-hour timestamps removed | `0` / `0` / `0` |
| Non-numeric / negative / zero / non-finite readings | `0` / `0` / `0` / `0` |
| Leading/trailing missing boundary rows trimmed | `1` |
| Non-hourly gaps detected / interior values imputed | `0` / `0` |
| **Final validated rows** | **`50,400`** (100% uniform 1-hour UTC intervals) |
| **Time span (UTC)** | `2015-01-01T00:00:00Z` to `2020-09-30T23:00:00Z` (5.75 years) |
| **Demand range (MW)** | Min `31,307.00` \| Mean `55,492.47` \| Median `55,092.00` \| Max `77,549.00` |

---

## Feature Engineering & Leakage Prevention

Every feature for target timestamp `t` is computed strictly from past observations `<= t - 1h` plus known calendar variables for `t`:

| Feature | Definition | Why It Helps |
|---|---|---|
| `lag_1h` | Load at `t - 1h` | Captures immediate short-term inertia |
| `lag_24h` | Load at `t - 24h` | Captures same-hour daily demand pattern |
| `lag_168h` | Load at `t - 168h` | Captures same-hour, same-weekday weekly cycle |
| `rolling_mean_24h` | Mean of `[t - 24h .. t - 1h]` | Captures recent 24-hour baseline demand level |
| `rolling_std_24h` | Sample std dev of `[t - 24h .. t - 1h]` | Captures recent intra-day load volatility |
| `hour_sin`, `hour_cos` | `sin(2π·hour/24)`, `cos(2π·hour/24)` | Cyclical encoding so hour `23` is adjacent to hour `0` |
| `day_of_week` | `0` (Mon) .. `6` (Sun) | Distinguishes industrial weekdays from weekends |
| `is_weekend` | `1` if Sat/Sun else `0` | Explicit weekend load drop indicator |

**Leakage Controls Verified by Automated Tests (`tests/test_features.py`):**
- `past_load = load_mw.shift(1)` is shifted **before** computing rolling statistics.
- Unit test `test_no_future_data_leakage_in_features` perturbs `load_mw[t]` by `+50,000 MW` and asserts every feature at timestamp `<= t` remains bit-for-bit identical.
- `StandardScaler` for Ridge Regression is wrapped inside a scikit-learn `Pipeline` fitted strictly on the training split.
- `recursive_forecast()` feeds each predicted hour `h` back into the rolling buffer as input to hour `h + 1` (never peeking at ground-truth future actuals).

---

## ML Model Comparison & Actual Metrics

All metrics below are genuine measured results stored in [`artifacts/metrics.json`](artifacts/metrics.json).

**Chronological Split (50,232 supervised rows after 168h warmup — zero shuffling):**
- **Train (70%):** `35,162` rows (`2015-01-08T00:00:00Z` -> `2019-01-12T01:00:00Z`)
- **Validation (15%):** `7,535` rows (`2019-01-12T02:00:00Z` -> `2019-11-22T00:00:00Z`)
- **Untouched Test (15%):** `7,535` rows (`2019-11-22T01:00:00Z` -> `2020-09-30T23:00:00Z`)

### 1. Validation Set (1-Step Ahead — Selection Criterion: Lowest RMSE)

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | Train Time | Selected |
|---|---:|---:|---:|---:|:---:|
| Naive 24h Persistence | 4,608.67 | 7,049.42 | 8.463% | 0.000 s | |
| Ridge Regression | 1,297.47 | 1,699.36 | 2.342% | 0.061 s | |
| **LightGBM Regressor** | **484.17** | **631.76** | **0.886%** | **2.071 s** | **Yes** |

### 2. Untouched Test Set — 1-Step Ahead vs. Genuine Recursive 24-Hour Rollout

| Model | Test 1-Step MAE (MW) | Test 1-Step RMSE (MW) | Test 1-Step MAPE (%) | Recursive 24h MAE (MW) | Recursive 24h RMSE (MW) | Recursive 24h MAPE (%) |
|---|---:|---:|---:|---:|---:|---:|
| Naive 24h Persistence | 4,057.64 | 6,146.95 | 7.714% | 4,289.27 | 6,166.82 | 8.239% |
| Ridge Regression | 1,239.96 | 1,610.56 | 2.345% | 3,113.47 | 4,302.82 | 5.997% |
| **LightGBM Regressor** | **562.66** | **757.26** | **1.086%** | **2,044.30** | **3,176.51** | **3.849%** |

*Recursive 24h evaluation spans 30 non-overlapping 24-hour origins inside the untouched test set (720 total forecast hours). LightGBM reduces untouched 1-step RMSE by **87.7%** and genuine recursive 24-hour RMSE by **48.5%** compared to the 24-hour persistence baseline.*

### 3. LightGBM Recursive Accuracy by Forecast Horizon (Untouched Test Set)

| Forecast Horizon | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---:|---:|---:|
| `+1h` | 435.35 | 506.53 | 1.053% |
| `+6h` | 2,695.70 | 4,375.12 | 4.874% |
| `+12h` | 2,716.36 | 4,037.24 | 4.702% |
| `+18h` | 2,016.10 | 2,928.56 | 3.646% |
| `+24h` | 1,478.03 | 1,767.21 | 3.553% |

### 4. Forecast vs. Actual Visualization (Untouched Test Set)

![VoltPredict Forecast vs Actual](artifacts/forecast_vs_actual.png)

---

## Measured API & Inference Latency Benchmarks

Benchmarked on local Python 3.14 (Windows host, isolated SQLite audit database, 3 warmup calls excluded) using the real final 168 hourly OPSD readings:

| Workload | Runs | p50 (ms) | Mean (ms) | p95 (ms) | Min / Max (ms) |
|---|---:|---:|---:|---:|---:|
| `GET /health` (HTTP + SQLite `SELECT 1`) | 50 | **6.91** | 7.17 | 11.65 | 3.13 / 12.28 |
| `POST /predict` (LightGBM 1-step model only) | 50 | **6.73** | 7.29 | 12.60 | 4.12 / 15.36 |
| `POST /predict` (End-to-end HTTP + Pydantic + Model + SQLite commit) | 50 | **28.58** | 31.15 | 46.57 | 22.87 / 72.48 |
| `POST /predict/24h` (LightGBM 24x recursive steps only) | 30 | **109.22** | 111.03 | 137.81 | 88.11 / 141.20 |
| `POST /predict/24h` (End-to-end HTTP + Pydantic + 24x Model + SQLite commit) | 30 | **131.02** | 134.07 | 162.52 | 112.56 / 168.62 |

**Live Docker Container Observations (`voltpredict-api:1.0.0`, `localhost:8000`):**
- `GET /health`: `1.2 – 8.4 ms`
- `POST /predict` (first cold inference): `146.25 ms` model (`223.71 ms` HTTP)
- `POST /predict/24h` (warm recursive 24-hour forecast): `97.92 ms` model (`123.09 ms` HTTP)
- Linux Docker predictions matched Windows host predictions bit-for-bit (`44,199.539 MW` for `+1h`, `67,507.406 MW` peak for `24h`).

---

## REST API Documentation & Risk Classification

Interactive OpenAPI / Swagger UI is served at **`http://localhost:8000/docs`**, and the interactive **Grid Control Room Web Dashboard** is served at **`http://localhost:8000/dashboard`**.

| Method & Path | Description | Status Codes |
|---|---|---|
| `GET /` | Service metadata and endpoint directory | `200` |
| `GET /dashboard` | Interactive HTML/SVG Grid Control Room web dashboard (1h/24h simulator, risk badges & live SQLite log) | `200` |
| `GET /health` | Liveness & readiness probe checking loaded model and SQLite `SELECT 1` | `200`, `503` |
| `POST /predict` | Predicts next 1-hour load (MW), tags risk, and logs to SQLite | `200`, `422`, `503` |
| `POST /predict/24h` | Genuine recursive 24-hour forecast with peak load/time, risk tag, and SQLite audit | `200`, `422`, `503` |
| `GET /metrics` | Real Phase 2 evaluation benchmarks + live SQLite audit telemetry | `200`, `503` |
| `GET /predictions/history` | Paginated SQLite prediction audit log (`limit`, `offset`, `risk_category`) | `200`, `422`, `503` |

### Configurable Demand Risk Categories

| Category | Default Threshold (Training Split Percentiles) | Override Env Var |
|---|---|---|
| `NORMAL` | `< 64,862.75 MW` (`< p75`) | — |
| `ELEVATED` | `64,862.75 MW` to `69,066.89 MW` (`p75` – `p90`) | `VOLTPREDICT_ELEVATED_THRESHOLD_MW` |
| `CRITICAL` | `>= 69,066.90 MW` (`>= p90`) | `VOLTPREDICT_CRITICAL_THRESHOLD_MW` |

> **Important Disclaimer:** Risk categories (`NORMAL`, `ELEVATED`, `CRITICAL`) are configurable bands derived from historical electricity demand percentiles. They do **not** represent real-time grid generation/transmission capacity or physical grid overload detection.

### Input Validation Rules (`app/schemas.py`)
- `last_timestamp`: Required ISO-8601 timestamp string (normalized to UTC); malformed strings or bare integers are rejected with `422`.
- `recent_loads_mw`: Required list of `168` to `8,760` consecutive hourly load readings in MW; negative values, `0`, booleans, strings, `NaN`, and `Infinity` are rejected with `422` before reaching the model or database.
- Unknown extra JSON keys are rejected (`extra="forbid"`).

---

## Example Requests & Responses

### `GET /health`

```bash
curl -s http://localhost:8000/health
```

```json
{
  "status": "ok",
  "service": "VoltPredict Grid Load Forecasting Microservice",
  "model_loaded": true,
  "model_name": "lightgbm_regressor",
  "min_history_hours": 168,
  "database_connected": true,
  "risk_thresholds": {
    "elevated_mw": 64862.75,
    "critical_mw": 69066.9,
    "basis": "Historical training load percentiles from Phase 2 (p75 = ELEVATED, p90 = CRITICAL; configurable via environment variables)",
    "disclaimer": "Risk categories (NORMAL, ELEVATED, CRITICAL) are configurable bands based on historical electricity demand levels and do NOT represent real-time grid capacity or physical grid overload detection."
  },
  "timestamp_utc": "2026-11-30T19:15:14Z"
}
```

### `POST /predict` (1-Hour Forecast)

Request body (`recent_loads_mw` contains 168 consecutive hourly MW readings ending at `last_timestamp`):

```json
{
  "last_timestamp": "2020-09-30T23:00:00Z",
  "recent_loads_mw": [46120.0, 44810.0, "... (168 total hourly readings) ...", 45512.0]
}
```

Actual observed response from the live Docker container:

```json
{
  "prediction_id": "6143900d-e4aa-4b2b-8643-729db6522930",
  "request_timestamp": "2026-11-30T19:15:14.798000Z",
  "model_name": "lightgbm_regressor",
  "target_timestamp": "2020-10-01T00:00:00Z",
  "predicted_load_mw": 44199.539,
  "peak_predicted_load_mw": 44199.539,
  "risk_category": "NORMAL",
  "risk_thresholds": {
    "elevated_mw": 64862.75,
    "critical_mw": 69066.9,
    "basis": "Historical training load percentiles from Phase 2 (p75 = ELEVATED, p90 = CRITICAL; configurable via environment variables)",
    "disclaimer": "Risk categories (NORMAL, ELEVATED, CRITICAL) are configurable bands based on historical electricity demand levels and do NOT represent real-time grid capacity or physical grid overload detection."
  },
  "prediction_latency_ms": 146.251
}
```

### `POST /predict/24h` (Recursive 24-Hour Forecast — Abbreviated Output)

```json
{
  "prediction_id": "791bc6e2-d338-4544-944a-1c580e795c22",
  "model_name": "lightgbm_regressor",
  "horizon_hours": 24,
  "forecasts": [
    {
      "step_ahead_hours": 1,
      "timestamp": "2020-10-01T00:00:00Z",
      "predicted_load_mw": 44199.539,
      "risk_category": "NORMAL"
    },
    "... (22 intermediate hourly steps) ...",
    {
      "step_ahead_hours": 24,
      "timestamp": "2020-10-01T23:00:00Z",
      "predicted_load_mw": 43872.211,
      "risk_category": "NORMAL"
    }
  ],
  "peak_predicted_load_mw": 67507.406,
  "peak_timestamp": "2020-10-01T09:00:00Z",
  "average_predicted_load_mw": 57327.065,
  "risk_category": "ELEVATED",
  "prediction_latency_ms": 97.92
}
```

### `GET /predictions/history?limit=5&risk_category=ELEVATED`

Returns paginated audit records stored in SQLite ordered newest-first (`prediction_id`, `endpoint`, `request_timestamp`, `horizon_hours`, `forecast_values`, `prediction_latency_ms`, `peak_predicted_load_mw`, `risk_category`, and active thresholds).

---

## Local Installation & Usage

### 1. Create Virtual Environment & Install Dependencies

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### 2. Run Data Ingestion (Phase 1)

Downloads the public OPSD CSV (or reuses cached `data/raw/opsd_time_series_60min_singleindex.csv`), validates and cleans it, and saves `data/processed/grid_load_clean.csv`:

```powershell
.venv\Scripts\python.exe -m src.ingest
```

### 3. Train & Evaluate Models (Phase 2)

Trains Naive 24h Persistence, Ridge Regression, and LightGBM chronologically and writes `artifacts/model.joblib`, `artifacts/metrics.json`, and `artifacts/forecast_vs_actual.png`:

```powershell
.venv\Scripts\python.exe -m src.train
```

### 4. Start the FastAPI Microservice (Phase 3)

```powershell
.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000/docs`** to explore and test every endpoint interactively.

### 5. Run the Automated Test Suite (39 Tests)

```powershell
.venv\Scripts\pytest.exe -v tests/
```

---

## Docker & Docker Compose Deployment

### Build & Run with Persistent SQLite Volume

```bash
docker compose up --build
```

- API listens on **`http://localhost:8000`** (Swagger UI at `http://localhost:8000/docs`).
- SQLite audit logs are stored at `/app/data/db/voltpredict.db` inside the named Docker volume **`voltpredict_sqlite_data`**, so audit history persists across container restarts (`docker compose down` followed by `docker compose up`).
- Container runs securely as non-root UID **`10001:10001`** with a built-in `HEALTHCHECK` probing `/health` every 30 seconds.

### Customizing Risk Thresholds in Docker

```bash
VOLTPREDICT_ELEVATED_THRESHOLD_MW=60000 VOLTPREDICT_CRITICAL_THRESHOLD_MW=68000 docker compose up
```

---

## Kubernetes Configuration

Manifests are located in [`k8s/deployment.yaml`](k8s/deployment.yaml) and [`k8s/service.yaml`](k8s/service.yaml).

**Configured Features:**
- `replicas: 2` with zero-downtime `RollingUpdate` (`maxUnavailable: 0`, `maxSurge: 1`)
- `readinessProbe` and `livenessProbe` targeting `GET /health` on port `8000`
- Resource `requests` (`250m` CPU, `512Mi` RAM) and `limits` (`1000m` CPU, `1Gi` RAM)
- Pod & container `securityContext` enforcing `runAsNonRoot: true`, UID/GID `10001`, `allowPrivilegeEscalation: false`, and dropped Linux capabilities
- `ClusterIP` Service (`voltpredict-api-service`) mapping cluster port `80` to container port `8000`

### Apply Locally (Minikube / Kind / Docker Desktop Kubernetes)

```bash
docker build -t voltpredict-api:1.0.0 .
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl port-forward svc/voltpredict-api-service 8000:80
```

> **Verification & Production Note:** Both manifests have been validated offline via `kubectl kustomize` (they have not been deployed to a live cloud Kubernetes cluster). Because `k8s/deployment.yaml` runs 2 replicas with pod-local `emptyDir` storage for demonstration, a production multi-replica deployment should point `VOLTPREDICT_DATABASE_URL` to a shared managed PostgreSQL database (already supported by SQLAlchemy without changing application code).

---

## CI/CD Pipeline (GitHub Actions)

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) triggers automatically on every `push` and `pull_request` to `main`/`master` (plus manual `workflow_dispatch`):

1. **`test` job:** Sets up Python 3.14 on `ubuntu-latest`, installs `libgomp1` and `requirements.txt`, and executes `pytest -v tests/`.
2. **`docker-verify` job:** Validates `docker compose config --quiet`, builds the Docker image (`docker build -t voltpredict-api:ci .`), launches the container, verifies `GET http://127.0.0.1:8000/health` returns HTTP `200`, and cleans up the test container.

---

## Project Structure

```text
VoltPredict/
├── src/
│   ├── __init__.py
│   ├── ingest.py                  # Phase 1: OPSD download, cleaning, validation & DQ report
│   ├── features.py                # Phase 2: 9 leakage-free features & recursive 24h forecaster
│   └── train.py                   # Phase 2: chronological split, 3-model comparison & artifacts
├── app/
│   ├── __init__.py
│   ├── db.py                      # Phase 3: SQLAlchemy 2.x ORM & SQLite audit log helpers
│   ├── schemas.py                 # Phase 3: Pydantic v2 validation & response models
│   ├── service.py                 # Phase 3: model serving, risk classification & audit orchestration
│   ├── main.py                    # Phase 3: FastAPI microservice, REST endpoints & /dashboard route
│   └── static/
│       └── dashboard.html         # Interactive Grid Control Room web UI (HTML/CSS/SVG)
├── docs/
│   └── screenshots/               # Live frontend dashboard & backend Swagger UI screenshots
├── tests/
│   ├── __init__.py
│   ├── test_ingest.py             # 10 tests: ingestion, cleaning, gap limits & caching
│   ├── test_features.py           # 9 tests: leakage checks, feature parity, training & recursion
│   ├── test_api.py                # 14 tests: REST endpoints, 422 validation, SQLite & HTTPX
│   └── test_devops.py             # 6+ tests: Dockerfile, Compose, K8s, CI, docs & env settings
├── data/
│   ├── raw/                       # Cached raw OPSD CSV (gitignored)
│   └── processed/
│       └── grid_load_clean.csv    # Validated 50,400-row hourly UTC dataset
├── artifacts/
│   ├── model.joblib               # Trained LightGBM regressor bundle + training stats
│   ├── metrics.json               # Real validation, 1-step test & recursive 24h test metrics
│   └── forecast_vs_actual.png     # Untouched test set comparison plot
├── k8s/
│   ├── deployment.yaml            # 2-replica Deployment with probes, limits & non-root security
│   └── service.yaml               # ClusterIP Service (80 -> 8000)
├── .github/
│   └── workflows/
│       └── ci.yml                 # Automated Pytest + Docker build & /health smoke-test CI
├── Dockerfile                     # Non-root Python 3.14 slim runtime image
├── docker-compose.yml             # Single-command local stack + persistent SQLite volume
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Engineering Honesty, Limitations & Future Work

- **Univariate demand features only:** Forecasts currently rely on historical demand lags, rolling statistics, and calendar features. Incorporating numerical weather forecasts (temperature, wind speed, solar irradiance) and national public holiday calendars would significantly reduce error during sudden weather shifts and holidays (the main driver of recursive `+6h` to `+12h` error).
- **Historical demand bands vs. physical grid capacity:** `NORMAL` / `ELEVATED` / `CRITICAL` risk levels reflect configurable historical percentiles (`p75` / `p90`), not live transmission line thermal ratings or real-time generation margins.
- **Database scaling:** SQLite with a Docker volume is ideal for single-node deployments and local reproducibility; multi-replica Kubernetes production deployments should switch `VOLTPREDICT_DATABASE_URL` to PostgreSQL.
- **Future enhancements:** Prediction intervals (quantile LightGBM for P10/P50/P90 uncertainty bands), Prometheus `/metrics` scraping format, scheduled drift monitoring, and automated model retraining pipelines.
