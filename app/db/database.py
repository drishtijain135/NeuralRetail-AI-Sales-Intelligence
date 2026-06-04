"""
app/db/database.py
──────────────────
SQLAlchemy async-compatible database engine and session factory.
"""

from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from tenacity import retry, stop_after_attempt, wait_fixed

from app.core.config import settings
from app.core.logging import logger


# ── Engine ───────────────────────────────────────────────────────────────────
engine = create_engine(
    settings.DATABASE_URL,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,          # Verify connection before use
    pool_recycle=3600,           # Recycle connections every hour
    echo=settings.APP_DEBUG,
)


# ── Session Factory ──────────────────────────────────────────────────────────
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


# ── ORM Base ─────────────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


# ── Dependency ───────────────────────────────────────────────────────────────
@contextmanager
def get_db() -> Generator[Session, None, None]:
    """Yield a database session; ensure cleanup on exit."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception as exc:
        session.rollback()
        logger.error(f"Database error: {exc}")
        raise
    finally:
        session.close()


def get_db_dependency() -> Generator[Session, None, None]:
    """FastAPI dependency wrapper for database session."""
    with get_db() as session:
        yield session


@retry(stop=stop_after_attempt(5), wait=wait_fixed(2))
def check_db_connection() -> bool:
    """Test database connectivity with retries."""
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    logger.info("Database connection verified")
    return True


def create_tables() -> None:
    """Create all tables defined in ORM models."""
    from app.db.models import Customer, Transaction, Product, Prediction  # noqa: F401
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created/verified")
