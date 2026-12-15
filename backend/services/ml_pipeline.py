"""ML training, evaluation, persistence, and inference pipeline."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

from backend.config import Settings, get_settings
from backend.models import PredictionRequest
from backend.services.preprocessing import (
    TARGET_COLUMN,
    build_preprocessor,
    load_and_clean_dataset,
    prepare_feature_frame,
)

MODEL_FILENAME = "best_model.joblib"
METRICS_FILENAME = "metrics.json"

# Historical naive prep ratios per meal when no custom baseline is supplied
NAIVE_PREP_RATIO = {
    "breakfast": 0.62,
    "lunch": 0.88,
    "snacks": 0.56,
    "dinner": 0.79,
}


@dataclass(frozen=True)
class LoadedArtifacts:
    """Persisted scikit-learn pipeline alongside its evaluation metadata."""

    pipeline: Pipeline
    metadata: dict[str, Any]


def _build_candidates(random_state: int) -> dict[str, Any]:
    return {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=220,
            max_depth=12,
            min_samples_leaf=3,
            random_state=random_state,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.06,
            max_depth=4,
            subsample=0.9,
            random_state=random_state,
        ),
    }


def _extract_feature_importances(pipeline: Pipeline, top_k: int = 8) -> list[dict[str, Any]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    if not hasattr(regressor, "feature_importances_"):
        return []

    raw_names = preprocessor.get_feature_names_out()
    importances = regressor.feature_importances_
    cleaned_items = [
        {
            "feature": str(name).replace("num__", "").replace("cat__", ""),
            "importance": round(float(score), 4),
        }
        for name, score in zip(raw_names, importances)
    ]
    cleaned_items.sort(key=lambda item: item["importance"], reverse=True)
    return cleaned_items[:top_k]


def train_and_evaluate(
    csv_path: Path | None = None,
    model_dir: Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train RandomForest vs GradientBoosting chronologically, persist winner & metrics."""
    settings = get_settings()
    resolved_csv = csv_path or settings.data_path
    resolved_model_dir = model_dir or settings.model_dir
    resolved_model_dir.mkdir(parents=True, exist_ok=True)

    cleaned = load_and_clean_dataset(resolved_csv)
    df = cleaned.dataframe

    X_all = prepare_feature_frame(df)
    y_all = df[TARGET_COLUMN].to_numpy(dtype=float)

    # Chronological holdout split prevents temporal leakage and ensures deterministic evaluation
    split_idx = int(math.floor(len(df) * (1.0 - test_size)))
    split_idx = max(10, min(len(df) - 5, split_idx))

    X_train, X_test = X_all.iloc[:split_idx], X_all.iloc[split_idx:]
    y_train, y_test = y_all[:split_idx], y_all[split_idx:]

    candidates = _build_candidates(random_state=random_state)
    results: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        preds = np.clip(pipeline.predict(X_test), 0.0, None)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))

        trained_pipelines[name] = pipeline
        results.append(
            {
                "model_name": name,
                "mae": round(mae, 3),
                "rmse": round(rmse, 3),
                "r2": round(r2, 4),
                "is_winner": False,
            }
        )

    # Select best model by lowest RMSE, breaking ties with highest R2
    best_entry = min(results, key=lambda item: (item["rmse"], -item["r2"]))
    best_name = str(best_entry["model_name"])
    for item in results:
        item["is_winner"] = item["model_name"] == best_name

    best_pipeline = trained_pipelines[best_name]
    feature_importances = _extract_feature_importances(best_pipeline)

    metadata: dict[str, Any] = {
        "active_model": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": int(random_state),
        "test_size": float(test_size),
        "dataset_name": resolved_csv.name,
        "candidates": results,
        "feature_importances": feature_importances,
        "preprocessing": {
            "rows_raw": cleaned.rows_raw,
            "rows_clean": cleaned.rows_clean,
            "rows_dropped": cleaned.rows_dropped,
            "missing_values_imputed": cleaned.missing_values_imputed,
        },
    }

    joblib.dump(best_pipeline, resolved_model_dir / MODEL_FILENAME)
    (resolved_model_dir / METRICS_FILENAME).write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


def load_model_and_metrics(
    model_dir: Path | None = None,
    csv_path: Path | None = None,
) -> LoadedArtifacts:
    """Load persisted model and metrics from disk, training once if artifacts do not exist."""
    settings = get_settings()
    resolved_model_dir = model_dir or settings.model_dir
    model_path = resolved_model_dir / MODEL_FILENAME
    metrics_path = resolved_model_dir / METRICS_FILENAME

    if not model_path.exists() or not metrics_path.exists():
        train_and_evaluate(csv_path=csv_path or settings.data_path, model_dir=resolved_model_dir)

    pipeline = joblib.load(model_path)
    metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
    return LoadedArtifacts(pipeline=pipeline, metadata=metadata)


def estimate_naive_baseline_prep(
    meal_type: str,
    weekday: str,
    enrolled_students: int,
    campus_event: str,
) -> int:
    """Estimate what traditional non-ML canteen rules would prepare."""
    ratio = NAIVE_PREP_RATIO.get(meal_type, 0.70)
    prep = enrolled_students * ratio
    if weekday in ("Saturday", "Sunday"):
        prep *= 0.82
    if campus_event != "none":
        prep *= 1.10
    return int(max(1, round(prep)))


def predict_meal_demand(
    artifacts: LoadedArtifacts,
    request: PredictionRequest,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run demand prediction and compute safety-buffered prep + waste/cost savings."""
    cfg = settings or get_settings()
    weekday = request.prediction_date.strftime("%A")

    row_df = pd.DataFrame(
        [
            {
                "meal_type": request.meal_type,
                "weekday": weekday,
                "is_holiday": int(request.is_holiday),
                "temperature_c": float(request.temperature_c),
                "is_rainy": int(request.is_rainy),
                "campus_event": request.campus_event,
                "enrolled_students": int(request.enrolled_students),
            }
        ]
    )
    features = prepare_feature_frame(row_df)

    raw_pred = float(artifacts.pipeline.predict(features)[0])
    predicted_demand = int(np.clip(round(raw_pred), 0, int(request.enrolled_students * 1.25)))
    recommended_prep_qty = int(math.ceil(predicted_demand * (1.0 + request.safety_buffer_pct / 100.0)))

    baseline_prep = (
        int(request.baseline_prep_qty)
        if request.baseline_prep_qty is not None
        else estimate_naive_baseline_prep(
            meal_type=request.meal_type,
            weekday=weekday,
            enrolled_students=request.enrolled_students,
            campus_event=request.campus_event,
        )
    )

    saved_meals = max(0, baseline_prep - recommended_prep_qty)
    saved_kg = round(saved_meals * cfg.kg_per_meal, 2)
    saved_cost = round(saved_meals * cfg.cost_per_meal_usd, 2)

    return {
        "weekday": weekday,
        "predicted_demand": predicted_demand,
        "recommended_prep_qty": recommended_prep_qty,
        "baseline_prep_qty": baseline_prep,
        "estimated_waste_saved_meals": saved_meals,
        "estimated_waste_saved_kg": saved_kg,
        "estimated_cost_saved": saved_cost,
        "model_used": str(artifacts.metadata["active_model"]),
    }


def get_dataset_summary(csv_path: Path | None = None) -> dict[str, Any]:
    """Compute descriptive statistics and meal-level waste breakdown from the dataset."""
    settings = get_settings()
    cleaned = load_and_clean_dataset(csv_path or settings.data_path)
    df = cleaned.dataframe

    total_prepared = int(df["prepared_qty"].sum())
    total_consumed = int(df["consumed_qty"].sum())
    total_wasted = int(df["wasted_qty"].sum())
    waste_rate = round((total_wasted / total_prepared * 100.0) if total_prepared > 0 else 0.0, 2)

    meal_order = ["breakfast", "lunch", "snacks", "dinner"]
    breakdown: list[dict[str, Any]] = []
    for meal in meal_order:
        sub = df[df["meal_type"] == meal]
        if sub.empty:
            continue
        prep_sum = float(sub["prepared_qty"].sum())
        waste_sum = float(sub["wasted_qty"].sum())
        breakdown.append(
            {
                "meal_type": meal,
                "records": int(len(sub)),
                "avg_prepared": round(float(sub["prepared_qty"].mean()), 1),
                "avg_consumed": round(float(sub["consumed_qty"].mean()), 1),
                "avg_wasted": round(float(sub["wasted_qty"].mean()), 1),
                "waste_rate_pct": round((waste_sum / prep_sum * 100.0) if prep_sum > 0 else 0.0, 2),
            }
        )

    return {
        "total_records": int(len(df)),
        "date_start": df["date"].min().date().isoformat(),
        "date_end": df["date"].max().date().isoformat(),
        "total_prepared_meals": total_prepared,
        "total_consumed_meals": total_consumed,
        "total_wasted_meals": total_wasted,
        "overall_waste_rate_pct": waste_rate,
        "meal_breakdown": breakdown,
    }
