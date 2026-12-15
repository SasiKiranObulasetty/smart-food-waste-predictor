"""Application configuration loaded from environment variables with project-relative defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Runtime settings for database, ML artifacts, dataset, and savings economics."""

    project_root: Path
    database_url: str
    data_path: Path
    model_dir: Path
    default_safety_buffer_pct: float
    kg_per_meal: float
    cost_per_meal_usd: float


def get_settings() -> Settings:
    """Return current runtime settings resolved from environment variables."""
    default_db_path = PROJECT_ROOT / "data" / "food_waste.db"
    default_db_url = f"sqlite:///{default_db_path.as_posix()}"

    return Settings(
        project_root=PROJECT_ROOT,
        database_url=os.getenv("DATABASE_URL", default_db_url),
        data_path=Path(os.getenv("DATA_PATH", str(PROJECT_ROOT / "data" / "canteen_meals.csv"))),
        model_dir=Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "artifacts"))),
        default_safety_buffer_pct=float(os.getenv("DEFAULT_SAFETY_BUFFER_PCT", "5.0")),
        kg_per_meal=float(os.getenv("KG_PER_MEAL", "0.35")),
        cost_per_meal_usd=float(os.getenv("COST_PER_MEAL_USD", "2.40")),
    )
