"""
app/api/routers/inventory.py
─────────────────────────────
FastAPI router for inventory optimization endpoints.

Endpoints:
  POST /inventory/reorder-check   – Check which products need reordering
  GET  /inventory/status          – Overall inventory health dashboard
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, status

from app.api.schemas.inventory import (
    InventoryProduct,
    InventoryStatusResponse,
    ReorderCheckRequest,
    ReorderCheckResponse,
)
from app.core.config import settings
from app.core.logging import logger
from app.ml.inventory.optimizer import InventoryOptimizer

router = APIRouter(prefix="/inventory", tags=["Inventory Optimization"])


def _load_products() -> Optional[pd.DataFrame]:
    paths = [
        Path("data/raw/products.parquet"),
        settings.model_path.parent.parent / "data" / "raw" / "products.parquet",
    ]
    for p in paths:
        if p.exists():
            return pd.read_parquet(p)
    return None


def _load_daily_demand() -> Optional[pd.DataFrame]:
    paths = [
        Path("data/processed/daily_demand.parquet"),
        settings.model_path.parent / "processed" / "daily_demand.parquet",
    ]
    for p in paths:
        if p.exists():
            return pd.read_parquet(p)
    return None


def _run_optimization(
    products: pd.DataFrame,
    daily_demand: pd.DataFrame,
    service_level: float = 0.95,
) -> pd.DataFrame:
    optimizer = InventoryOptimizer(service_level=service_level)
    return optimizer.optimize_catalog(products, daily_demand)


@router.post(
    "/reorder-check",
    response_model=ReorderCheckResponse,
    summary="Check which products need reordering",
    description="""
    Computes EOQ, Safety Stock, and Reorder Point for each product
    using recent demand history.

    Returns products that are at or below their reorder point,
    with suggested order quantities.
    """,
)
async def reorder_check(request: ReorderCheckRequest):
    """Identify products needing reorder and compute suggested quantities."""
    products = _load_products()
    daily_demand = _load_daily_demand()

    if products is None or daily_demand is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Product or demand data not available. Run data generation first.",
        )

    # Filter to requested products
    if request.product_ids:
        products = products[products["product_id"].isin(request.product_ids)]
        if products.empty:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="None of the requested product IDs found.",
            )

    try:
        optimized = _run_optimization(products, daily_demand, request.service_level)
    except Exception as exc:
        logger.error(f"Inventory optimization failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Optimization failed: {str(exc)}",
        )

    optimizer = InventoryOptimizer(service_level=request.service_level)
    summary = optimizer.inventory_summary(optimized)
    reorder_df = optimizer.reorder_recommendations(optimized)

    reorder_items = [
        InventoryProduct(
            product_id=str(row["product_id"]),
            name=str(row.get("name", "")),
            category=str(row.get("category", "")),
            current_stock=float(row.get("current_stock", 0)),
            reorder_point=float(row.get("reorder_point_optimized", 0)),
            safety_stock=float(row.get("safety_stock_optimized", 0)),
            eoq=float(row.get("eoq_optimized", 0)),
            days_of_supply=float(row.get("days_of_supply", 0)),
            avg_daily_demand=float(row.get("avg_daily_demand", 0)),
            needs_reorder=bool(row.get("needs_reorder", False)),
            stockout_risk=str(row.get("stockout_risk", "OK")),
            suggested_order_qty=float(row.get("suggested_order_qty", 0)),
            estimated_reorder_cost=float(row.get("estimated_reorder_cost", 0)),
        )
        for _, row in reorder_df.iterrows()
    ]

    logger.info(
        f"Reorder check | products={len(optimized)} | "
        f"needs_reorder={summary['needs_reorder']} | "
        f"critical={summary['critical_stockout']}"
    )

    return ReorderCheckResponse(
        checked_at=datetime.utcnow(),
        **summary,
        reorder_items=reorder_items,
    )


@router.get(
    "/status",
    response_model=InventoryStatusResponse,
    summary="Overall inventory health status",
    description="Returns a summary of inventory health across all products.",
)
async def inventory_status(
    category: Optional[str] = Query(default=None, description="Filter by category"),
):
    """Get overall inventory health dashboard data."""
    products = _load_products()
    daily_demand = _load_daily_demand()

    if products is None or daily_demand is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Data not available.",
        )

    if category:
        products = products[products["category"].str.lower() == category.lower()]

    try:
        optimized = _run_optimization(products, daily_demand)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Optimization failed: {str(exc)}",
        )

    optimizer = InventoryOptimizer()
    summary = optimizer.inventory_summary(optimized)

    # Category breakdown
    cat_stats = (
        optimized.groupby("category")
        .agg(
            products=("product_id", "nunique"),
            needs_reorder=("needs_reorder", "sum"),
            critical=("stockout_risk", lambda x: (x == "Critical").sum()),
            inventory_value=("current_stock", "sum"),
            avg_days_of_supply=("days_of_supply", lambda x: x[x < float("inf")].mean()),
        )
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )

    return InventoryStatusResponse(
        as_of=datetime.utcnow(),
        **summary,
        by_category=cat_stats,
    )
