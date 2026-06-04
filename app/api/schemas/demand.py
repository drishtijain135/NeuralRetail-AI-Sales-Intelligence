"""
app/api/schemas/demand.py
──────────────────────────
Pydantic request/response schemas for demand forecasting endpoints.
"""

from datetime import date, datetime
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class DemandForecastRequest(BaseModel):
    """Request body for POST /demand/forecast"""

    product_id: str = Field(..., description="Product identifier, e.g. 'P00001'")
    horizon_days: int = Field(
        default=30, ge=1, le=365, description="Number of days to forecast ahead"
    )
    include_promo: bool = Field(
        default=False, description="Assume promotional period in forecast horizon"
    )

    model_config = {"json_schema_extra": {"example": {"product_id": "P00001", "horizon_days": 30, "include_promo": False}}}


class ForecastPoint(BaseModel):
    """Single forecast data point."""

    date: datetime
    prophet_yhat: float = Field(..., description="Prophet model prediction")
    xgb_yhat: float = Field(..., description="XGBoost model prediction")
    ensemble_yhat: float = Field(..., description="Ensemble (blended) prediction")
    yhat_lower: float = Field(..., description="80% confidence lower bound")
    yhat_upper: float = Field(..., description="80% confidence upper bound")


class DemandForecastResponse(BaseModel):
    """Response for demand forecast."""

    product_id: str
    forecast_generated_at: datetime
    horizon_days: int
    model_version: str = "ensemble_v1"
    forecast: List[ForecastPoint]
    total_predicted_units: float
    avg_daily_units: float

    model_config = {"json_schema_extra": {
        "example": {
            "product_id": "P00001",
            "forecast_generated_at": "2024-06-01T00:00:00",
            "horizon_days": 30,
            "model_version": "ensemble_v1",
            "forecast": [],
            "total_predicted_units": 450.0,
            "avg_daily_units": 15.0,
        }
    }}


class DemandHistoryPoint(BaseModel):
    """Single historical demand record."""

    date: datetime
    daily_units: float
    daily_revenue: float
    promo_flag: bool


class DemandHistoryResponse(BaseModel):
    """Response for GET /demand/history/{product_id}"""

    product_id: str
    start_date: datetime
    end_date: datetime
    total_records: int
    history: List[DemandHistoryPoint]
    avg_daily_units: float
    total_units: float
    total_revenue: float
