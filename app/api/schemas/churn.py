"""
app/api/schemas/churn.py
─────────────────────────
Pydantic schemas for churn prediction endpoints.
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class ChurnPredictRequest(BaseModel):
    """Request body for POST /churn/predict"""

    customer_ids: Optional[List[str]] = Field(
        default=None,
        description="Customer IDs to score. If None, scores all customers.",
    )
    threshold: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="Probability threshold above which customer is flagged at-risk.",
    )

    model_config = {"json_schema_extra": {
        "example": {"customer_ids": ["C000001", "C000002"], "threshold": 0.5}
    }}


class ChurnScore(BaseModel):
    customer_id: str
    churn_probability: float = Field(..., ge=0.0, le=1.0)
    is_at_risk: bool
    risk_tier: str = Field(..., description="Low | Medium | High")


class ChurnPredictResponse(BaseModel):
    predicted_at: datetime
    total_scored: int
    at_risk_count: int
    at_risk_rate_pct: float
    model_version: str = "lgbm_v1"
    threshold_used: float
    scores: List[ChurnScore]


class AtRiskCustomer(BaseModel):
    customer_id: str
    churn_probability: float
    risk_tier: str
    days_since_last_order: Optional[float] = None
    total_spend: Optional[float] = None
    purchase_frequency: Optional[int] = None
