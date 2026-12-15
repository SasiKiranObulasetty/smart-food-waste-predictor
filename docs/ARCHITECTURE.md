# System Architecture — Smart Food Waste Predictor

## 1. Problem & Domain Context
College canteens and hostel dining halls experience daily demand swings driven by day-of-week patterns, academic holidays, weather (temperature and rain), campus events (`exam_week`, `tech_fest`, `sports_day`, `orientation`), and student enrollment. Without demand forecasting, kitchens rely on static preparation ratios, leading to persistent over-preparation waste or occasional meal stockouts.

## 2. High-Level Architecture

```mermaid
flowchart LR
    UI["Static Web UI (/)\nHTML + CSS + Vanilla JS"] -->|"REST JSON (/api/*)"| API["FastAPI Backend\nbackend/app.py"]
    API -->|"Forecast & Eval"| ML["ML Pipeline\nRandomForest vs GradientBoosting"]
    API -->|"ORM Queries"| DB[("SQLite Database\nprediction_logs & model_runs")]
    ML -->|"Read & Clean"| CSV[("Dataset\ndata/canteen_meals.csv")]
    ML -->|"Persist Model & Metrics"| ART["Artifacts\nbest_model.joblib & metrics.json"]
```

## 3. ML Pipeline & Leakage Prevention
1. **Ingestion & Cleaning (`backend/services/preprocessing.py`)**:
   - Validates required CSV columns (`date`, `meal_type`, `weekday`, `is_holiday`, `temperature_c`, `is_rainy`, `campus_event`, `enrolled_students`, `prepared_qty`, `consumed_qty`, `wasted_qty`).
   - Drops malformed rows lacking valid dates, valid meal categories, or non-negative target/enrollment values.
   - Imputes non-target covariates (`weekday` from `date`, `temperature_c` median, binary weather/holiday flags to `0`, `campus_event` to `"none"`).
   - Derives `is_weekend` deterministically.
2. **Chronological Split Before Fitting (`backend/services/ml_pipeline.py`)**:
   - Sorts records chronologically by `(date, meal_type)` and splits 80% train / 20% holdout test **before** fitting any scaler or encoder.
   - Wraps `ColumnTransformer` (`StandardScaler` on numeric features + `OneHotEncoder(handle_unknown="ignore")` on categorical features) inside each `sklearn.pipeline.Pipeline`.
3. **Model Selection & Persistence**:
   - Trains and evaluates `RandomForestRegressor` and `GradientBoostingRegressor` on MAE, RMSE, and $R^2$.
   - Selects the winner by lowest RMSE (tie-breaking on highest $R^2$), extracts feature importances, and persists `best_model.joblib` and `metrics.json`.
4. **Safety Buffer & Savings Economics**:
   - Applies configurable safety buffer (`recommended_prep_qty = ceil(predicted_demand * (1 + safety_buffer_pct / 100))`) to prevent stockouts.
   - Compares recommended preparation against the traditional naive baseline (or user-supplied baseline) to compute meals saved, kilograms avoided (`KG_PER_MEAL`, default `0.35 kg`), and cost savings (`COST_PER_MEAL_USD`, default `$2.40`).

## 4. Database Schema (`backend/models.py`)
- **`prediction_logs`**: Stores input conditions, predicted demand, recommended prep quantity, safety buffer, baseline prep, estimated waste/cost savings, and post-service reconciliation (`actual_consumed_qty`, `actual_prepared_qty`, `actual_wasted_qty`, `prediction_error`).
- **`model_runs`**: Tracks historical retraining runs, candidate metrics JSON, train/test split sizes, and active model flag.

## 5. API Surface (`backend/app.py`)
- `GET /` — Serves the interactive single-page dashboard.
- `GET /health` — Verifies SQLite connectivity and active ML model readiness.
- `GET /api/metrics` — Returns active evaluation metrics, candidate comparison, and feature importances.
- `POST /api/model/retrain` — Retrains both regressors on the dataset and persists the winning pipeline.
- `POST /api/predict` — Validates forecast inputs via Pydantic, runs inference, computes savings, and logs to SQLite.
- `GET /api/predictions` — Returns logged forecasts, optional `meal_type` filter, and aggregate savings/MAE telemetry.
- `PATCH /api/predictions/{prediction_id}/actuals` — Records actual end-of-service consumption and updates prediction error.
- `GET /api/dataset/summary` — Returns historical dataset totals and per-meal waste rate statistics.
