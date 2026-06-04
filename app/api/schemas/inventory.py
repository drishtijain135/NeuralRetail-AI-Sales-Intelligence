"""
app/api/schemas/inventory.py + revenue.py
──────────────────────────────────────────
"""

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ── Inventory ─────────────────────────────────────────────────────────────────

class ReorderCheckRequest(BaseModel):
    product_ids: Optional[List[str]] = Field(
        default=None, description="Products to check. None = all products."
    )
    service_level: float = Field(
        default=0.95, ge=0.5, le=0.999,
        description="Target service level for safety stock calculation.",
    )

    model_config = {"json_schema_extra": {"example": {"service_level": 0.95}}}


class InventoryProduct(BaseModel):
    product_id: str
    name: Optional[str] = None
    category: Optional[str] = None
    current_stock: float
    reorder_point: float
    safety_stock: float
    eoq: float
    days_of_supply: float
    avg_daily_demand: float
    needs_reorder: bool
    stockout_risk: str
    suggested_order_qty: Optional[float] = None
    estimated_reorder_cost: Optional[float] = None


class ReorderCheckResponse(BaseModel):
    checked_at: datetime
    total_products: int
    needs_reorder: int
    critical_stockout: int
    warning: int
    ok: int
    total_inventory_value: float
    avg_days_of_supply: float
    reorder_rate_pct: float
    reorder_items: List[InventoryProduct]


class InventoryStatusResponse(BaseModel):
    as_of: datetime
    total_products: int
    critical_stockout: int
    warning: int
    ok: int
    total_inventory_value: float
    avg_days_of_supply: float
    reorder_rate_pct: float
    by_category: List[Dict]


# ── Revenue ───────────────────────────────────────────────────────────────────

class RevenueSummaryResponse(BaseModel):
    as_of: datetime
    period_label: str

    # Totals
    total_revenue: float
    total_orders: int
    total_units_sold: int
    total_customers: int
    avg_order_value: float
    revenue_per_customer: float

    # Growth (vs prior period)
    revenue_growth_pct: Optional[float] = None
    order_growth_pct: Optional[float] = None
    customer_growth_pct: Optional[float] = None

    # Breakdowns
    revenue_by_month: List[Dict]
    revenue_by_category: List[Dict]
    revenue_by_channel: List[Dict]
    top_products: List[Dict]
    top_customers: List[Dict]

    # Margin
    gross_profit: Optional[float] = None
    gross_margin_pct: Optional[float] = None
