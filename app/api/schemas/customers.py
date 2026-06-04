"""
app/api/schemas/customers.py
──────────────────────────────
Pydantic schemas for customer segmentation endpoints.
"""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class SegmentRequest(BaseModel):
    """Request body for POST /customers/segment"""

    customer_ids: Optional[List[str]] = Field(
        default=None,
        description="Specific customer IDs to segment. If None, segments all customers.",
    )
    n_clusters: int = Field(default=5, ge=2, le=20, description="Number of KMeans clusters")
    use_rfm: bool = Field(default=True, description="Include rule-based RFM labelling")

    model_config = {"json_schema_extra": {"example": {"n_clusters": 5, "use_rfm": True}}}


class CustomerSegment(BaseModel):
    """Single customer with segment info."""

    customer_id: str
    rfm_segment: Optional[str] = None
    cluster: Optional[int] = None
    cluster_name: Optional[str] = None
    recency_days: Optional[float] = None
    purchase_frequency: Optional[float] = None
    avg_order_value: Optional[float] = None
    total_spend: Optional[float] = None
    rfm_score: Optional[float] = None
    r_score: Optional[int] = None
    f_score: Optional[int] = None
    m_score: Optional[int] = None


class SegmentSummary(BaseModel):
    """Aggregated stats per segment."""

    segment_name: str
    customer_count: int
    avg_recency: float
    avg_frequency: float
    avg_monetary: float
    total_revenue: float
    revenue_share_pct: float
    color: Optional[str] = None
    description: Optional[str] = None


class SegmentResponse(BaseModel):
    """Response for POST /customers/segment"""

    segmented_at: datetime
    total_customers: int
    segments: List[SegmentSummary]
    customers: Optional[List[CustomerSegment]] = None


class CustomerProfileResponse(BaseModel):
    """Response for GET /customers/{id}/profile"""

    customer_id: str
    email: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    region: Optional[str] = None
    signup_date: Optional[datetime] = None
    rfm_segment: Optional[str] = None
    cluster_name: Optional[str] = None
    recency_days: Optional[float] = None
    purchase_frequency: Optional[float] = None
    avg_order_value: Optional[float] = None
    total_spend: Optional[float] = None
    rfm_score: Optional[float] = None
    churn_probability: Optional[float] = None
    is_churned: Optional[bool] = None
    last_purchase_date: Optional[datetime] = None
