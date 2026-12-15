"""Tests for ML pipeline training reproducibility, R2 threshold, persistence, and savings math."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

from backend.config import get_settings
from backend.models import PredictionRequest
from backend.services.ml_pipeline import (
    load_model_and_metrics,
    predict_meal_demand,
    train_and_evaluate,
)


def test_train_and_evaluate_reproducibility_and_r2_threshold(isolated_env: dict[str, Path]) -> None:
    run_one = train_and_evaluate(
        csv_path=isolated_env["data_path"],
        model_dir=isolated_env["model_dir"],
        test_size=0.2,
        random_state=42,
    )
    run_two = train_and_evaluate(
        csv_path=isolated_env["data_path"],
        model_dir=isolated_env["model_dir"],
        test_size=0.2,
        random_state=42,
    )

    assert len(run_one["candidates"]) == 2
    names = {c["model_name"] for c in run_one["candidates"]}
    assert names == {"RandomForestRegressor", "GradientBoostingRegressor"}

    for candidate in run_one["candidates"]:
        assert candidate["r2"] > 0.7, f"Expected R2 > 0.7 for {candidate['model_name']}, got {candidate['r2']}"
        assert candidate["mae"] > 0
        assert candidate["rmse"] >= candidate["mae"]

    assert run_one["candidates"] == run_two["candidates"]
    assert run_one["active_model"] == run_two["active_model"]
    assert (isolated_env["model_dir"] / "best_model.joblib").exists()
    assert (isolated_env["model_dir"] / "metrics.json").exists()


def test_predict_meal_demand_safety_buffer_and_savings(isolated_env: dict[str, Path]) -> None:
    artifacts = load_model_and_metrics(
        model_dir=isolated_env["model_dir"],
        csv_path=isolated_env["data_path"],
    )
    settings = get_settings()

    req = PredictionRequest(
        prediction_date=date(2026, 3, 4),  # Wednesday
        meal_type="lunch",
        is_holiday=False,
        temperature_c=25.0,
        is_rainy=False,
        campus_event="none",
        enrolled_students=1260,
        safety_buffer_pct=10.0,
        baseline_prep_qty=1150,
    )
    result = predict_meal_demand(artifacts=artifacts, request=req, settings=settings)

    assert result["weekday"] == "Wednesday"
    assert 400 <= result["predicted_demand"] <= 1260
    expected_rec = math.ceil(result["predicted_demand"] * 1.10)
    assert result["recommended_prep_qty"] == expected_rec
    assert result["baseline_prep_qty"] == 1150
    expected_saved = max(0, 1150 - expected_rec)
    assert result["estimated_waste_saved_meals"] == expected_saved
    assert result["estimated_waste_saved_kg"] == round(expected_saved * settings.kg_per_meal, 2)
    assert result["estimated_cost_saved"] == round(expected_saved * settings.cost_per_meal_usd, 2)
