# Smart Food Waste Predictor

An end-to-end machine learning forecasting system and operational dashboard designed to help college canteens and hostel kitchens predict daily meal demand, eliminate chronic over-preparation waste, and prevent meal stockouts.

---

## 1. Overview & Problem Statement

College canteens and hostel dining halls operate with thin margins and highly volatile daily attendance. Turnout swings sharply across weekdays vs. weekends, academic holidays, rainy weather, campus events (`exam_week`, `tech_fest`, `sports_day`, `orientation`), and fluctuating enrollment. When kitchens prepare food using static rules of thumb, they either throw away dozens of unconsumed meals every day or run short during unexpected demand spikes.

**Smart Food Waste Predictor** solves this with a leak-free scikit-learn regression pipeline, a FastAPI + SQLite backend, and a single-page operational web dashboard for kitchen managers.

## 2. Motivation & Objectives

- **Predict meal-level demand accurately** using calendar, weather, campus event, and enrollment features.
- **Compare candidate ensemble models systematically** (`RandomForestRegressor` vs. `GradientBoostingRegressor`) on a chronological holdout split using MAE, RMSE, and $R^2$.
- **Translate predictions into actionable kitchen prep** by applying a configurable safety buffer (`recommended_prep_qty`) and quantifying avoided waste in meals, kilograms, and cost savings relative to naive preparation.
- **Close the feedback loop** by persisting predictions to SQLite and allowing staff to log actual consumed/prepared quantities to audit live MAE.

## 3. Key Features

- **Multi-Month Canteen Dataset (`data/canteen_meals.csv`)**: 724 realistic meal records spanning `2025-09-01` through `2026-02-28` across `breakfast`, `lunch`, `snacks`, and `dinner`.
- **Leakage-Safe ML Pipeline**: Chronological 80/20 split (`579` train / `145` test rows) before fitting `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`), persisted via `joblib` (`best_model.joblib` + `metrics.json`).
- **Observed Model Benchmark (`random_state=42`)**:
  - **GradientBoostingRegressor (Active Winner)**: MAE `25.32`, RMSE `32.66`, $R^2$ `0.9776`
  - **RandomForestRegressor**: MAE `27.00`, RMSE `35.39`, $R^2$ `0.9737`
- **FastAPI REST API & SQLite Persistence**:
  - `POST /api/predict` — Forecasts demand, applies safety buffer, computes kg/cost savings, and logs the forecast.
  - `PATCH /api/predictions/{prediction_id}/actuals` — Records actual end-of-service consumption and updates prediction error.
  - `GET /api/predictions` — Lists forecast history (filterable by `meal_type`) with cumulative waste/cost savings and live MAE.
  - `GET /api/metrics` & `POST /api/model/retrain` — Inspects evaluation metrics, feature importances, and retrains candidate models on demand.
  - `GET /api/dataset/summary` & `GET /health` — Historical waste breakdown and service health check.
- **Interactive Web Dashboard (`/`)**:
  - Daily Demand Forecaster form with live weekday detection, holiday/rain toggles, and visual baseline comparison bars.
  - Model Evaluation & Comparison card with candidate metrics table, top feature importances, and historical per-meal waste breakdown.
  - Predicted vs. Actual Log & Savings Tracker with modal actuals entry.

## 4. Tech Stack

- **Data & ML**: Python, `pandas`, `numpy`, `scikit-learn`, `joblib`
- **Backend & Storage**: `FastAPI`, `Uvicorn`, `Pydantic v2`, `SQLAlchemy`, `SQLite`
- **Frontend**: Vanilla `HTML5`, `CSS3`, `JavaScript` (served directly by FastAPI at `/`)
- **Testing**: `pytest`, `httpx` (`fastapi.testclient.TestClient`)
- **Deployment**: `Docker`, `Docker Compose`, `Render` (`render.yaml`)

## 5. Architecture

```mermaid
flowchart LR
    UI["Web Dashboard (/)\nHTML + CSS + JS"] -->|"REST JSON (/api/*)"| API["FastAPI App\nbackend/app.py"]
    API -->|"Forecast & Retrain"| ML["ML Pipeline\nRandomForest vs GradientBoosting"]
    API -->|"SQLAlchemy ORM"| DB[("SQLite DB\nprediction_logs & model_runs")]
    ML -->|"Load & Clean"| CSV[("Dataset\ndata/canteen_meals.csv")]
    ML -->|"Persist"| ART["Model Artifacts\nbest_model.joblib & metrics.json"]
```

For full schema and pipeline details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 6. Directory Structure

```text
Smart_Food_Waste_Predictor/
├── backend/
│   ├── __init__.py
│   ├── app.py                  # FastAPI routes, lifespan, and static UI mount
│   ├── config.py               # Environment-driven configuration
│   ├── db.py                   # SQLAlchemy engine & session dependency
│   ├── models.py               # ORM tables & Pydantic v2 validation schemas
│   └── services/
│       ├── __init__.py
│       ├── preprocessing.py    # Schema checks, imputation, ColumnTransformer
│       ├── ml_pipeline.py      # Model training, comparison, persistence, inference
│       └── tracker.py          # SQLite CRUD, actuals reconciliation, savings totals
├── data/
│   └── canteen_meals.csv       # 724-row multi-month campus canteen dataset
├── deploy/
│   ├── .env.example
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── render.yaml
├── docs/
│   └── ARCHITECTURE.md
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── scripts/
│   └── generate_data.py        # Deterministic synthetic canteen dataset generator
├── tests/
│   ├── conftest.py             # Isolated tmp_path SQLite DB & model artifacts
│   ├── test_api.py             # API integration, 400/404/422 validation tests
│   ├── test_ml_pipeline.py     # Reproducibility, R2 > 0.7, safety buffer & savings
│   └── test_preprocessing.py   # Cleaning, negative row filtering, imputation
├── .gitignore
├── README.md
└── requirements.txt
```

## 7. Prerequisites & Local Setup

1. Create and activate a Python virtual environment (Python 3.11+ recommended):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Regenerate the dataset:
   ```bash
   python scripts/generate_data.py
   ```

## 8. Environment Variables

Copy `deploy/.env.example` to `.env` if you wish to customize defaults:

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./data/food_waste.db` | SQLAlchemy database connection string |
| `DATA_PATH` | `./data/canteen_meals.csv` | Path to training/evaluation CSV dataset |
| `MODEL_DIR` | `./artifacts` | Directory for `best_model.joblib` and `metrics.json` |
| `DEFAULT_SAFETY_BUFFER_PCT` | `5.0` | Default safety buffer percentage |
| `KG_PER_MEAL` | `0.35` | Estimated food weight per meal in kg |
| `COST_PER_MEAL_USD` | `2.40` | Estimated preparation cost per meal in USD |

## 9. Verified Run & Test Commands

### Run the Application
```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` in your browser for the dashboard, or `http://localhost:8000/docs` for interactive OpenAPI documentation.

### Run the Test Suite
```bash
python -m pytest tests -v
```
**Verified Result**: `12 passed` across `tests/test_api.py`, `tests/test_ml_pipeline.py`, and `tests/test_preprocessing.py` (with isolated temporary SQLite databases and artifact directories via `tmp_path`).

## 10. Deployment (`deploy/`)

Container and PaaS deployment manifests are included under `deploy/`:
- `deploy/Dockerfile` and `deploy/docker-compose.yml` are ready for container environments:
  ```bash
  docker compose -f deploy/docker-compose.yml up --build
  ```
  *(Note: Docker daemon is not installed on the local Windows build host, so container image builds were not executed locally.)*
- `deploy/render.yaml` provides a ready-to-deploy Render web service blueprint with `/health` check wiring.

## 11. Limitations & Future Improvements

- **Synthetic Historical Corpus**: `data/canteen_meals.csv` is deterministically generated to simulate realistic campus seasonality, weather, and event dynamics; replacing it with live POS/mess-card swipe exports will capture institution-specific habits.
- **Single-Campus Economics**: `KG_PER_MEAL` and `COST_PER_MEAL_USD` use uniform constants rather than dish-level recipe weights or ingredient pricing.
- **Unauthenticated Operations UI**: Designed as an internal campus kitchen operations tool; adding role-based authentication is recommended before exposing to public networks.
