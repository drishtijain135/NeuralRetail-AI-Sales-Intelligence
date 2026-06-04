"""
app/api/routers/revenue.py
───────────────────────────
FastAPI router for revenue analytics endpoints.

Endpoints:
  GET /revenue/summary   – Aggregated revenue KPIs and breakdowns
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, status

from app.api.schemas.revenue import RevenueSummaryRequest, RevenueSummaryResponse
from app.core.logging import logger

router = APIRouter(prefix="/revenue", tags=["Revenue Analytics"])


def _load_transactions() -> Optional[pd.DataFrame]:
    paths = [
        Path("data/raw/transactions.parquet"),
        Path("data/raw/transactions.parquet"),
    ]
    for p in paths:
        if p.exists():
            df = pd.read_parquet(p)
            df["transaction_date"] = pd.to_datetime(df["transaction_date"])
            return df
    return None


def _load_products() -> Optional[pd.DataFrame]:
    p = Path("data/raw/products.parquet")
    return pd.read_parquet(p) if p.exists() else None


def _period_dates(period: str) -> tuple:
    """Return (start_date, end_date) for a named period."""
    end = datetime.utcnow()
    mapping = {
        "last_30_days": end - timedelta(days=30),
        "last_90_days": end - timedelta(days=90),
        "last_year": end - timedelta(days=365),
        "all_time": datetime(2019, 1, 1),
    }
    start = mapping.get(period, end - timedelta(days=90))
    return start, end


def _compute_revenue_metrics(
    tx: pd.DataFrame,
    products: Optional[pd.DataFrame],
    start: datetime,
    end: datetime,
) -> dict:
    """Core revenue computation from transactions DataFrame."""
    mask = (tx["transaction_date"] >= start) & (tx["transaction_date"] <= end)
    df = tx[mask & ~tx["is_returned"]].copy()

    if df.empty:
        return {}

    total_revenue = float(df["total_amount"].sum())
    total_orders = int(df["transaction_id"].nunique())
    total_units = int(df["quantity"].sum())
    unique_customers = int(df["customer_id"].nunique())
    aov = total_revenue / max(total_orders, 1)
    rpc = total_revenue / max(unique_customers, 1)

    # Gross profit (requires product cost data)
    gross_profit = total_revenue * 0.38  # Approximate ~38% margin if no cost data
    if products is not None:
        merged = df.merge(
            products[["product_id", "cost_price"]], on="product_id", how="left"
        )
        merged["cost_total"] = merged["cost_price"].fillna(0) * merged["quantity"]
        gross_profit = float(df["total_amount"].sum() - merged["cost_total"].sum())
    gross_margin_pct = round(gross_profit / max(total_revenue, 1) * 100, 2)

    # Revenue by month
    df["month"] = df["transaction_date"].dt.to_period("M").astype(str)
    rev_month = (
        df.groupby("month")["total_amount"].sum().round(2).reset_index()
        .rename(columns={"total_amount": "revenue"})
        .to_dict(orient="records")
    )

    # Revenue by category (requires product join)
    rev_category = []
    if products is not None:
        cat_df = df.merge(
            products[["product_id", "category"]], on="product_id", how="left"
        )
        rev_category = (
            cat_df.groupby("category")["total_amount"]
            .sum().round(2).reset_index()
            .rename(columns={"total_amount": "revenue"})
            .sort_values("revenue", ascending=False)
            .head(10)
            .to_dict(orient="records")
        )

    # Revenue by channel
    rev_channel = (
        df.groupby("channel")["total_amount"]
        .sum().round(2).reset_index()
        .rename(columns={"total_amount": "revenue"})
        .to_dict(orient="records")
    )

    # Top products
    top_products = (
        df.groupby("product_id")
        .agg(revenue=("total_amount", "sum"), units=("quantity", "sum"))
        .reset_index().sort_values("revenue", ascending=False).head(10)
        .round(2).to_dict(orient="records")
    )

    # Top customers by spend
    top_customers = (
        df.groupby("customer_id")
        .agg(revenue=("total_amount", "sum"), orders=("transaction_id", "nunique"))
        .reset_index().sort_values("revenue", ascending=False).head(10)
        .round(2).to_dict(orient="records")
    )

    return {
        "total_revenue": round(total_revenue, 2),
        "total_orders": total_orders,
        "total_units_sold": total_units,
        "unique_customers": unique_customers,
        "avg_order_value": round(aov, 2),
        "revenue_per_customer": round(rpc, 2),
        "gross_profit": round(gross_profit, 2),
        "gross_margin_pct": gross_margin_pct,
        "revenue_by_month": rev_month,
        "revenue_by_category": rev_category,
        "revenue_by_channel": rev_channel,
        "top_products": top_products,
        "top_customers": top_customers,
    }


@router.get(
    "/summary",
    response_model=RevenueSummaryResponse,
    summary="Revenue analytics summary",
    description="""
    Returns comprehensive revenue KPIs for a given time period:
    - Total revenue, orders, units, customers
    - Average order value and revenue per customer
    - Gross profit and margin
    - Period-over-period growth rates
    - Breakdowns by month, category, channel
    - Top products and customers
    """,
)
async def revenue_summary(
    period: str = Query(
        default="last_90_days",
        description="last_30_days | last_90_days | last_year | all_time",
    ),
    compare_previous: bool = Query(default=True),
    start_date: Optional[str] = Query(default=None, description="Override: YYYY-MM-DD"),
    end_date: Optional[str] = Query(default=None, description="Override: YYYY-MM-DD"),
):
    """Return revenue summary and KPIs."""
    tx = _load_transactions()
    products = _load_products()

    if tx is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Transaction data not available. Run data generation first.",
        )

    # Determine date range
    if start_date and end_date:
        start = datetime.strptime(start_date, "%Y-%m-%d")
        end = datetime.strptime(end_date, "%Y-%m-%d")
        period_label = f"{start_date} to {end_date}"
    else:
        start, end = _period_dates(period)
        # Clamp to actual data range
        data_end = tx["transaction_date"].max()
        data_start = tx["transaction_date"].min()
        end = min(end, data_end)
        start = max(start, data_start)
        period_label = period.replace("_", " ").title()

    metrics = _compute_revenue_metrics(tx, products, start, end)
    if not metrics:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No transactions found for the requested period.",
        )

    # Period-over-period growth
    revenue_growth = order_growth = customer_growth = None
    if compare_previous:
        delta = end - start
        prev_start = start - delta
        prev_metrics = _compute_revenue_metrics(tx, products, prev_start, start)
        if prev_metrics:
            def _growth(curr, prev):
                if prev > 0:
                    return round((curr - prev) / prev * 100, 2)
                return None

            revenue_growth = _growth(metrics["total_revenue"], prev_metrics["total_revenue"])
            order_growth = _growth(metrics["total_orders"], prev_metrics["total_orders"])
            customer_growth = _growth(metrics["unique_customers"], prev_metrics["unique_customers"])

    logger.info(
        f"Revenue summary | period={period_label} | "
        f"revenue=${metrics['total_revenue']:,.0f} | "
        f"orders={metrics['total_orders']:,}"
    )

    return RevenueSummaryResponse(
        as_of=datetime.utcnow(),
        period_label=period_label,
        start_date=start,
        end_date=end,
        revenue_growth_pct=revenue_growth,
        order_growth_pct=order_growth,
        customer_growth_pct=customer_growth,
        **metrics,
    )
