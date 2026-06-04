"""
app/core/config.py
──────────────────
Central configuration management using pydantic-settings.
All settings are loaded from environment variables / .env file.
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Application ─────────────────────────────────────────────────────────
    APP_NAME: str = "NeuralRetail"
    APP_ENV: str = "development"
    APP_DEBUG: bool = True
    APP_SECRET_KEY: str = "change-me-in-production"
    APP_VERSION: str = "1.0.0"

    # ── API Server ───────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_WORKERS: int = 4
    API_RELOAD: bool = True

    # ── CORS ────────────────────────────────────────────────────────────────
    ALLOWED_ORIGINS: List[str] = ["*"]

    # ── PostgreSQL ───────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql://neuralretail:neuralretail_secret@localhost:5432/neuralretail"

    # ── Redis ────────────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL_SECONDS: int = 300

    # ── MLflow ───────────────────────────────────────────────────────────────
    MLFLOW_TRACKING_URI: str = "http://localhost:5001"
    MLFLOW_EXPERIMENT_NAME: str = "neuralretail"
    MLFLOW_ARTIFACT_ROOT: str = "./mlflow/artifacts"

    # ── Dashboard ────────────────────────────────────────────────────────────
    API_BASE_URL: str = "http://localhost:8000"

    # ── Data Generation ──────────────────────────────────────────────────────
    NUM_CUSTOMERS: int = 50_000
    NUM_PRODUCTS: int = 2_000
    NUM_TRANSACTIONS: int = 500_000
    DATA_START_DATE: str = "2021-01-01"
    DATA_END_DATE: str = "2024-12-31"
    RANDOM_SEED: int = 42

    # ── ML Training ──────────────────────────────────────────────────────────
    MODEL_SAVE_PATH: str = "./data/models"
    TRAIN_TEST_SPLIT: float = 0.8
    FORECAST_HORIZON_DAYS: int = 30
    CHURN_THRESHOLD: float = 0.5

    # ── Logging ──────────────────────────────────────────────────────────────
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"
    LOG_FILE: str = "./logs/neuralretail.log"

    # ── Computed properties ──────────────────────────────────────────────────
    @property
    def is_production(self) -> bool:
        return self.APP_ENV == "production"

    @property
    def model_path(self) -> Path:
        p = Path(self.MODEL_SAVE_PATH)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @field_validator("LOG_LEVEL")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() not in valid:
            raise ValueError(f"LOG_LEVEL must be one of {valid}")
        return v.upper()


@lru_cache()
def get_settings() -> Settings:
    """Return cached settings instance (singleton)."""
    return Settings()


# Convenience export
settings = get_settings()
