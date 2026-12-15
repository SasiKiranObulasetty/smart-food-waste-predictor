"""Database engine, session factory, and initialization helpers."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import get_settings


class Base(DeclarativeBase):
    """Base declarative class for all ORM models."""


_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None
_active_db_url: str | None = None


def _ensure_sqlite_parent(db_url: str) -> None:
    if db_url.startswith("sqlite:///") and not db_url.endswith(":memory:"):
        raw_path = db_url.replace("sqlite:///", "", 1)
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)


def configure_database(database_url: str | None = None) -> Engine:
    """Create or reconfigure the SQLAlchemy engine and session factory."""
    global _engine, _SessionLocal, _active_db_url

    target_url = database_url or get_settings().database_url
    if _engine is not None and _active_db_url == target_url:
        return _engine

    if _engine is not None:
        _engine.dispose()

    _ensure_sqlite_parent(target_url)
    connect_args = {"check_same_thread": False} if target_url.startswith("sqlite") else {}
    _engine = create_engine(target_url, connect_args=connect_args, future=True)
    _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False, expire_on_commit=False)
    _active_db_url = target_url
    return _engine


def init_db(database_url: str | None = None) -> None:
    """Initialize database engine and create all ORM tables idempotently."""
    # Import ORM models so Base.metadata has all tables registered before create_all.
    import backend.models  # noqa: F401

    engine = configure_database(database_url)
    Base.metadata.create_all(bind=engine)


def get_session_factory() -> sessionmaker[Session]:
    """Return the active sessionmaker, initializing defaults if needed."""
    if _SessionLocal is None:
        init_db()
    assert _SessionLocal is not None
    return _SessionLocal


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped database session."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
