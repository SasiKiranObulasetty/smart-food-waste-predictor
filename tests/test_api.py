"""End-to-end API integration, validation, negative-input, and error-handling tests."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_frontend_and_health_endpoints(client: TestClient) -> None:
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "Smart Food Waste Predictor" in root_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "connected"
    assert body["active_model"] in {"RandomForestRegressor", "GradientBoostingRegressor"}
    assert body["active_model_r2"] > 0.7


def test_metrics_and_dataset_summary_endpoints(client: TestClient) -> None:
    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()
    assert len(metrics["candidates"]) == 2
    assert any(c["is_winner"] for c in metrics["candidates"])
    assert len(metrics["feature_importances"]) > 0

    summary_resp = client.get("/api/dataset/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert summary["total_records"] >= 700
    assert len(summary["meal_breakdown"]) == 4


def test_predict_and_log_actuals_workflow(client: TestClient) -> None:
    predict_payload = {
        "prediction_date": "2026-03-06",
        "meal_type": "dinner",
        "is_holiday": False,
        "temperature_c": 21.0,
        "is_rainy": True,
        "campus_event": "exam_week",
        "enrolled_students": 1280,
        "safety_buffer_pct": 5.0,
        "baseline_prep_qty": 1050,
    }
    pred_resp = client.post("/api/predict", json=predict_payload)
    assert pred_resp.status_code == 201
    created = pred_resp.json()
    pred_id = created["id"]
    assert created["weekday"] == "Friday"
    assert created["predicted_demand"] > 0
    assert created["recommended_prep_qty"] >= created["predicted_demand"]

    actual_consumed = created["predicted_demand"] - 18
    patch_resp = client.patch(
        f"/api/predictions/{pred_id}/actuals",
        json={
            "actual_consumed_qty": actual_consumed,
            "actual_prepared_qty": created["recommended_prep_qty"],
        },
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["actual_consumed_qty"] == actual_consumed
    assert updated["prediction_error"] == -18
    assert updated["actual_wasted_qty"] == max(0, created["recommended_prep_qty"] - actual_consumed)

    list_resp = client.get("/api/predictions?meal_type=dinner")
    assert list_resp.status_code == 200
    listed = list_resp.json()
    assert listed["summary"]["total_forecasts"] == 1
    assert listed["summary"]["actuals_logged_count"] == 1
    assert listed["summary"]["avg_abs_prediction_error_meals"] == 18.0
    assert len(listed["items"]) == 1


def test_reject_negative_and_invalid_prediction_inputs(client: TestClient) -> None:
    base_payload = {
        "prediction_date": "2026-03-06",
        "meal_type": "lunch",
        "is_holiday": False,
        "temperature_c": 24.0,
        "is_rainy": False,
        "campus_event": "none",
        "enrolled_students": 1250,
        "safety_buffer_pct": 5.0,
    }

    # Negative enrolled_students
    r1 = client.post("/api/predict", json={**base_payload, "enrolled_students": -50})
    assert r1.status_code == 422

    # Negative safety_buffer_pct
    r2 = client.post("/api/predict", json={**base_payload, "safety_buffer_pct": -5.0})
    assert r2.status_code == 422

    # Negative baseline_prep_qty
    r3 = client.post("/api/predict", json={**base_payload, "baseline_prep_qty": -10})
    assert r3.status_code == 422

    # Invalid meal_type
    r4 = client.post("/api/predict", json={**base_payload, "meal_type": "midnight_feast"})
    assert r4.status_code == 422

    # Extreme impossible temperature
    r5 = client.post("/api/predict", json={**base_payload, "temperature_c": -90.0})
    assert r5.status_code == 422


def test_actuals_validation_and_error_codes(client: TestClient) -> None:
    # Negative actual_consumed_qty rejected with 422
    neg_resp = client.patch("/api/predictions/1/actuals", json={"actual_consumed_qty": -12})
    assert neg_resp.status_code == 422

    # Non-existent prediction id returns 404
    missing_resp = client.patch("/api/predictions/9999/actuals", json={"actual_consumed_qty": 500})
    assert missing_resp.status_code == 404

    # Invalid meal_type filter on GET /api/predictions returns 400
    bad_filter = client.get("/api/predictions?meal_type=brunch")
    assert bad_filter.status_code == 400


def test_retrain_endpoint_updates_model_and_records_run(client: TestClient) -> None:
    resp = client.post("/api/model/retrain", json={"test_size": 0.2, "random_state": 42})
    assert resp.status_code == 200
    data = resp.json()
    assert data["active_model"] in {"RandomForestRegressor", "GradientBoostingRegressor"}
    winner = next(c for c in data["candidates"] if c["is_winner"])
    assert winner["r2"] > 0.7
