"""SQLAlchemy ORM tables and Pydantic request/response schemas."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Boolean, Date, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.db import Base

MealType = Literal["breakfast", "lunch", "snacks", "dinner"]
CampusEventType = Literal["none", "exam_week", "tech_fest", "sports_day", "orientation"]


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class PredictionLog(Base):
    """Persisted daily meal demand forecast and optional actual consumption reconciliation."""

    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    meal_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    weekday: Mapped[str] = mapped_column(String(16), nullable=False)
    is_holiday: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    temperature_c: Mapped[float] = mapped_column(Float, nullable=False)
    is_rainy: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    campus_event: Mapped[str] = mapped_column(String(32), nullable=False, default="none")
    enrolled_students: Mapped[int] = mapped_column(Integer, nullable=False)

    predicted_demand: Mapped[int] = mapped_column(Integer, nullable=False)
    recommended_prep_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    safety_buffer_pct: Mapped[float] = mapped_column(Float, nullable=False)
    baseline_prep_qty: Mapped[int] = mapped_column(Integer, nullable=False)
    estimated_waste_saved_meals: Mapped[int] = mapped_column(Integer, nullable=False)
    estimated_waste_saved_kg: Mapped[float] = mapped_column(Float, nullable=False)
    estimated_cost_saved: Mapped[float] = mapped_column(Float, nullable=False)
    model_used: Mapped[str] = mapped_column(String(64), nullable=False)

    actual_consumed_qty: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    actual_prepared_qty: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    actual_wasted_qty: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    prediction_error: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    logged_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    actuals_logged_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class ModelRun(Base):
    """Audit log of ML training/evaluation runs and winning model metrics."""

    __tablename__ = "model_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    candidates_json: Mapped[str] = mapped_column(Text, nullable=False)
    mae: Mapped[float] = mapped_column(Float, nullable=False)
    rmse: Mapped[float] = mapped_column(Float, nullable=False)
    r2: Mapped[float] = mapped_column(Float, nullable=False)
    train_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    test_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    dataset_path: Mapped[str] = mapped_column(String(256), nullable=False)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)


class PredictionRequest(BaseModel):
    """Validated payload for requesting a daily meal demand forecast."""

    prediction_date: date
    meal_type: MealType
    is_holiday: bool = False
    temperature_c: float = Field(..., ge=-20.0, le=60.0)
    is_rainy: bool = False
    campus_event: CampusEventType = "none"
    enrolled_students: int = Field(..., gt=0, le=50000)
    safety_buffer_pct: float = Field(default=5.0, ge=0.0, le=50.0)
    baseline_prep_qty: Optional[int] = Field(default=None, gt=0, le=60000)


class ActualsLogRequest(BaseModel):
    """Validated payload for recording actual end-of-service canteen quantities."""

    actual_consumed_qty: int = Field(..., ge=0, le=60000)
    actual_prepared_qty: Optional[int] = Field(default=None, ge=0, le=60000)


class RetrainRequest(BaseModel):
    """Validated parameters for model retraining and holdout evaluation."""

    test_size: float = Field(default=0.2, gt=0.05, lt=0.5)
    random_state: int = Field(default=42, ge=0, le=100000)


class PredictionEntry(BaseModel):
    """Serialized prediction record including optional logged actuals."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    prediction_date: date
    meal_type: str
    weekday: str
    is_holiday: bool
    temperature_c: float
    is_rainy: bool
    campus_event: str
    enrolled_students: int
    predicted_demand: int
    recommended_prep_qty: int
    safety_buffer_pct: float
    baseline_prep_qty: int
    estimated_waste_saved_meals: int
    estimated_waste_saved_kg: float
    estimated_cost_saved: float
    model_used: str
    actual_consumed_qty: Optional[int] = None
    actual_prepared_qty: Optional[int] = None
    actual_wasted_qty: Optional[int] = None
    prediction_error: Optional[int] = None
    logged_at: datetime
    actuals_logged_at: Optional[datetime] = None


class CandidateMetric(BaseModel):
    """Holdout evaluation metrics for a single candidate regression model."""

    model_name: str
    mae: float
    rmse: float
    r2: float
    is_winner: bool


class FeatureImportanceItem(BaseModel):
    """Feature importance score extracted from the winning tree ensemble."""

    feature: str
    importance: float


class PreprocessingStats(BaseModel):
    """Summary of dataset ingestion and cleaning checks."""

    rows_raw: int
    rows_clean: int
    rows_dropped: int
    missing_values_imputed: int


class ModelEvaluationResponse(BaseModel):
    """Active ML pipeline evaluation report comparing candidate regressors."""

    active_model: str
    trained_at: str
    train_rows: int
    test_rows: int
    random_state: int
    test_size: float
    candidates: list[CandidateMetric]
    feature_importances: list[FeatureImportanceItem]
    preprocessing: PreprocessingStats


class SavingsSummaryResponse(BaseModel):
    """Aggregated food waste reduction and forecast accuracy telemetry."""

    total_forecasts: int
    actuals_logged_count: int
    total_waste_saved_meals: int
    total_waste_saved_kg: float
    total_cost_saved_usd: float
    avg_abs_prediction_error_meals: Optional[float] = None
    avg_actual_wasted_meals: Optional[float] = None


class PredictionListResponse(BaseModel):
    """Paginated prediction history plus aggregated savings telemetry."""

    summary: SavingsSummaryResponse
    items: list[PredictionEntry]


class MealBreakdownItem(BaseModel):
    """Historical dataset averages broken down by meal type."""

    meal_type: str
    records: int
    avg_prepared: float
    avg_consumed: float
    avg_wasted: float
    waste_rate_pct: float


class DatasetSummaryResponse(BaseModel):
    """Descriptive statistics of the historical canteen dataset."""

    total_records: int
    date_start: str
    date_end: str
    total_prepared_meals: int
    total_consumed_meals: int
    total_wasted_meals: int
    overall_waste_rate_pct: float
    meal_breakdown: list[MealBreakdownItem]


class HealthResponse(BaseModel):
    """Service health probe payload."""

    status: str
    database: str
    active_model: str
    active_model_r2: float
