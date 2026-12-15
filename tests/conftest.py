"""Pytest fixtures providing isolated temporary SQLite DB and model artifact directories."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

PROJ_DIR = Path(__file__).resolve().parent.parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from backend.app import app  # noqa: E402
from backend.db import configure_database  # noqa: E402


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Isolate SQLite DB and ML artifact directory inside pytest tmp_path."""
    db_path = tmp_path / "test_food_waste.db"
    model_dir = tmp_path / "artifacts"
    model_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("DATA_PATH", str(PROJ_DIR / "data" / "canteen_meals.csv"))

    app.state.artifacts = None
    configure_database(f"sqlite:///{db_path.as_posix()}")

    return {
        "db_path": db_path,
        "model_dir": model_dir,
        "data_path": PROJ_DIR / "data" / "canteen_meals.csv",
    }


@pytest.fixture()
def client(isolated_env: dict[str, Path]) -> TestClient:
    """Provide a FastAPI TestClient with lifespan initialized against isolated storage."""
    with TestClient(app) as test_client:
        yield test_client
