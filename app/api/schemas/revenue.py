"""
app/api/schemas/revenue.py
───────────────────────────
Pydantic schemas for revenue analytics endpoints.
"""

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class RevenueSummaryRequest(BaseModel):
    start_date: Optional[str] = Field(default=None, description="YYYY-MM-DD")
    end_date: Optional[str] = Field(default=None, description="YYYY-MM-DD")
    period: str = Field(
        default="last_90_days",
        description="Preset: last_30_days | last_90_days | last_year | all_time",
    )
    compare_previous: bool = Field(default=True)

    model_config = {"json_schema_extra": {"example": {"period": "last_90_days", "compare_previous": True}}}


class RevenueSummaryResponse(BaseModel):
    as_of: datetime
    period_label: str
    start_date: datetime
    end_date: datetime

    total_revenue: float
    total_orders: int
    total_units_sold: int
    unique_customers: int
    avg_order_value: float
    revenue_per_customer: float
    gross_profit: float
    gross_margin_pct: float

    # MoM / YoY growth
    revenue_growth_pct: Optional[float] = None
    order_growth_pct: Optional[float] = None
    customer_growth_pct: Optional[float] = None

    # Breakdowns
    revenue_by_month: List[Dict]
    revenue_by_category: List[Dict]
    revenue_by_channel: List[Dict]
    top_products: List[Dict]
    top_customers: List[Dict]
