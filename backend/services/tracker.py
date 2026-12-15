"""Persistence and analytics service for prediction logs, model runs, and waste savings."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from backend.models import ActualsLogRequest, ModelRun, PredictionLog, PredictionRequest


def record_model_run(db: Session, metadata: dict[str, Any], dataset_path: str) -> ModelRun:
    """Persist an evaluation run in model_runs and mark prior runs inactive."""
    existing_active = db.scalars(select(ModelRun).where(ModelRun.is_active.is_(True))).all()
    for run in existing_active:
        run.is_active = False

    winner = next(
        (c for c in metadata["candidates"] if c["is_winner"]),
        metadata["candidates"][0],
    )

    run = ModelRun(
        model_name=str(metadata["active_model"]),
        candidates_json=json.dumps(metadata["candidates"]),
        mae=float(winner["mae"]),
        rmse=float(winner["rmse"]),
        r2=float(winner["r2"]),
        train_rows=int(metadata["train_rows"]),
        test_rows=int(metadata["test_rows"]),
        dataset_path=dataset_path,
        is_active=True,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def save_prediction(
    db: Session,
    request: PredictionRequest,
    prediction_result: dict[str, Any],
) -> PredictionLog:
    """Persist a new demand forecast and estimated savings to SQLite."""
    entry = PredictionLog(
        prediction_date=request.prediction_date,
        meal_type=request.meal_type,
        weekday=str(prediction_result["weekday"]),
        is_holiday=request.is_holiday,
        temperature_c=request.temperature_c,
        is_rainy=request.is_rainy,
        campus_event=request.campus_event,
        enrolled_students=request.enrolled_students,
        predicted_demand=int(prediction_result["predicted_demand"]),
        recommended_prep_qty=int(prediction_result["recommended_prep_qty"]),
        safety_buffer_pct=request.safety_buffer_pct,
        baseline_prep_qty=int(prediction_result["baseline_prep_qty"]),
        estimated_waste_saved_meals=int(prediction_result["estimated_waste_saved_meals"]),
        estimated_waste_saved_kg=float(prediction_result["estimated_waste_saved_kg"]),
        estimated_cost_saved=float(prediction_result["estimated_cost_saved"]),
        model_used=str(prediction_result["model_used"]),
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def log_actual_consumption(
    db: Session,
    prediction_id: int,
    payload: ActualsLogRequest,
) -> PredictionLog:
    """Record actual consumed/prepared quantities and compute prediction error."""
    entry = db.get(PredictionLog, prediction_id)
    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction log with id={prediction_id} was not found.",
        )

    actual_prepared = (
        int(payload.actual_prepared_qty)
        if payload.actual_prepared_qty is not None
        else entry.recommended_prep_qty
    )
    actual_wasted = max(0, actual_prepared - payload.actual_consumed_qty)
    prediction_error = payload.actual_consumed_qty - entry.predicted_demand

    entry.actual_consumed_qty = payload.actual_consumed_qty
    entry.actual_prepared_qty = actual_prepared
    entry.actual_wasted_qty = actual_wasted
    entry.prediction_error = prediction_error
    entry.actuals_logged_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(entry)
    return entry


def list_predictions_and_summary(
    db: Session,
    meal_type: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Return recent prediction logs along with aggregate savings & actuals error metrics."""
    all_rows = db.scalars(select(PredictionLog).order_by(desc(PredictionLog.id))).all()

    total_forecasts = len(all_rows)
    total_saved_meals = sum(r.estimated_waste_saved_meals for r in all_rows)
    total_saved_kg = round(sum(r.estimated_waste_saved_kg for r in all_rows), 2)
    total_cost_saved = round(sum(r.estimated_cost_saved for r in all_rows), 2)

    with_actuals = [r for r in all_rows if r.actual_consumed_qty is not None and r.prediction_error is not None]
    avg_abs_error = (
        round(sum(abs(r.prediction_error) for r in with_actuals) / len(with_actuals), 2)
        if with_actuals
        else None
    )
    avg_actual_wasted = (
        round(
            sum(r.actual_wasted_qty for r in with_actuals if r.actual_wasted_qty is not None) / len(with_actuals),
            2,
        )
        if with_actuals
        else None
    )

    filtered_items = [
        r for r in all_rows if meal_type is None or r.meal_type == meal_type.lower().strip()
    ][:limit]

    return {
        "summary": {
            "total_forecasts": total_forecasts,
            "actuals_logged_count": len(with_actuals),
            "total_waste_saved_meals": total_saved_meals,
            "total_waste_saved_kg": total_saved_kg,
            "total_cost_saved_usd": total_cost_saved,
            "avg_abs_prediction_error_meals": avg_abs_error,
            "avg_actual_wasted_meals": avg_actual_wasted,
        },
        "items": filtered_items,
    }
