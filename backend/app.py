"""FastAPI application serving the Smart Food Waste Predictor API and static frontend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.db import get_db, init_db
from backend.models import (
    ActualsLogRequest,
    DatasetSummaryResponse,
    HealthResponse,
    ModelEvaluationResponse,
    PredictionEntry,
    PredictionListResponse,
    PredictionRequest,
    RetrainRequest,
)
from backend.services.ml_pipeline import (
    LoadedArtifacts,
    get_dataset_summary,
    load_model_and_metrics,
    predict_meal_demand,
    train_and_evaluate,
)
from backend.services.preprocessing import VALID_MEAL_TYPES
from backend.services.tracker import (
    list_predictions_and_summary,
    log_actual_consumption,
    record_model_run,
    save_prediction,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def ensure_app_ready(application: FastAPI) -> LoadedArtifacts:
    """Idempotently initialize SQLite schema and load/train ML model artifacts."""
    settings = get_settings()
    init_db(settings.database_url)

    artifacts: LoadedArtifacts | None = getattr(application.state, "artifacts", None)
    if artifacts is None:
        artifacts = load_model_and_metrics(
            model_dir=settings.model_dir,
            csv_path=settings.data_path,
        )
        application.state.artifacts = artifacts
    return artifacts


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Startup and shutdown lifecycle for database and ML model initialization."""
    ensure_app_ready(application)
    yield


app = FastAPI(
    title="Smart Food Waste Predictor",
    description="ML-powered campus canteen demand forecasting, prep optimization, and waste savings tracker.",
    version="1.0.0",
    lifespan=lifespan,
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _get_artifacts() -> LoadedArtifacts:
    return ensure_app_ready(app)


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Serve the single-page web UI."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frontend UI not found.")
    return FileResponse(index_path)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Verify database connectivity and loaded ML model readiness."""
    db.execute(text("SELECT 1"))
    artifacts = _get_artifacts()
    winner = next(
        (c for c in artifacts.metadata["candidates"] if c["is_winner"]),
        artifacts.metadata["candidates"][0],
    )
    return HealthResponse(
        status="ok",
        database="connected",
        active_model=str(artifacts.metadata["active_model"]),
        active_model_r2=float(winner["r2"]),
    )


@app.get("/api/metrics", response_model=ModelEvaluationResponse, tags=["Model"])
def get_model_metrics() -> ModelEvaluationResponse:
    """Return active model evaluation metrics, candidate comparison, and feature importances."""
    artifacts = _get_artifacts()
    return ModelEvaluationResponse(**artifacts.metadata)


@app.post("/api/model/retrain", response_model=ModelEvaluationResponse, tags=["Model"])
def retrain_models(
    payload: RetrainRequest | None = None,
    db: Session = Depends(get_db),
) -> ModelEvaluationResponse:
    """Retrain RandomForestRegressor and GradientBoostingRegressor and persist the winner."""
    params = payload or RetrainRequest()
    settings = get_settings()

    try:
        metadata = train_and_evaluate(
            csv_path=settings.data_path,
            model_dir=settings.model_dir,
            test_size=params.test_size,
            random_state=params.random_state,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    app.state.artifacts = load_model_and_metrics(
        model_dir=settings.model_dir,
        csv_path=settings.data_path,
    )
    record_model_run(db=db, metadata=metadata, dataset_path=settings.data_path.name)
    return ModelEvaluationResponse(**metadata)


@app.post(
    "/api/predict",
    response_model=PredictionEntry,
    status_code=status.HTTP_201_CREATED,
    tags=["Forecasting"],
)
def predict_demand(
    request: PredictionRequest,
    db: Session = Depends(get_db),
) -> PredictionEntry:
    """Predict daily meal demand, recommended prep quantity, and estimated waste/cost savings."""
    settings = get_settings()
    artifacts = _get_artifacts()
    result = predict_meal_demand(artifacts=artifacts, request=request, settings=settings)
    entry = save_prediction(db=db, request=request, prediction_result=result)
    return PredictionEntry.model_validate(entry)


@app.get("/api/predictions", response_model=PredictionListResponse, tags=["Tracking"])
def get_predictions(
    meal_type: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> PredictionListResponse:
    """List logged forecasts with predicted-vs-actual comparison and cumulative savings."""
    if meal_type is not None:
        normalized = meal_type.lower().strip()
        if normalized not in VALID_MEAL_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid meal_type '{meal_type}'. Must be one of: {', '.join(sorted(VALID_MEAL_TYPES))}.",
            )
        meal_type = normalized

    data = list_predictions_and_summary(db=db, meal_type=meal_type, limit=limit)
    return PredictionListResponse(
        summary=data["summary"],
        items=[PredictionEntry.model_validate(item) for item in data["items"]],
    )


@app.patch("/api/predictions/{prediction_id}/actuals", response_model=PredictionEntry, tags=["Tracking"])
def update_actuals(
    prediction_id: int,
    payload: ActualsLogRequest,
    db: Session = Depends(get_db),
) -> PredictionEntry:
    """Log actual consumed/prepared meal counts for an existing forecast and compute error."""
    if prediction_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="prediction_id must be a positive integer.",
        )
    updated = log_actual_consumption(db=db, prediction_id=prediction_id, payload=payload)
    return PredictionEntry.model_validate(updated)


@app.get("/api/dataset/summary", response_model=DatasetSummaryResponse, tags=["Analytics"])
def dataset_summary() -> DatasetSummaryResponse:
    """Return historical canteen dataset summary and per-meal waste rate breakdown."""
    settings = get_settings()
    try:
        summary = get_dataset_summary(settings.data_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return DatasetSummaryResponse(**summary)
