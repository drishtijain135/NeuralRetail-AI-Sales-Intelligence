"""
app/api/routers/demand.py
──────────────────────────
FastAPI router for demand forecasting endpoints.

Endpoints:
  POST /demand/forecast          – Generate demand forecast for a product
  GET  /demand/history/{id}      – Retrieve historical demand for a product
"""

from datetime import datetime
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.schemas.demand import (
    DemandForecastRequest,
    DemandForecastResponse,
    DemandHistoryPoint,
    DemandHistoryResponse,
    ForecastPoint,
)
from app.core.config import settings
from app.core.logging import logger
from app.ml.forecasting.ensemble import get_forecaster
from app.utils.helpers import cached

router = APIRouter(prefix="/demand", tags=["Demand Forecasting"])


def _load_daily_demand() -> Optional[pd.DataFrame]:
    """Load processed daily demand from parquet."""
    path = settings.model_path.parent / "processed" / "daily_demand.parquet"
    if path.exists():
        return pd.read_parquet(path)
    # fallback to data/processed
    alt = "data/processed/daily_demand.parquet"
    try:
        return pd.read_parquet(alt)
    except Exception:
        return None


@router.post(
    "/forecast",
    response_model=DemandForecastResponse,
    summary="Generate demand forecast for a product",
    description="""
    Uses a Prophet + XGBoost ensemble model to forecast daily demand
    for the specified product over the requested horizon.

    Returns point estimates plus 80% confidence intervals.
    """,
)
async def forecast_demand(request: DemandForecastRequest):
    """Generate demand forecast for a single product."""
    product_id = request.product_id.upper()

    # Load forecaster from registry
    forecaster = get_forecaster(product_id)
    if forecaster is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No trained forecast model found for product '{product_id}'. "
                   f"Run the training pipeline first.",
        )

    # Load last-known demand for recursive XGBoost forecast
    daily = _load_daily_demand()
    last_known = None
    if daily is not None:
        last_known = daily[daily["product_id"] == product_id].tail(90)

    try:
        fc_df = forecaster.predict(
            horizon_days=request.horizon_days,
            last_known_df=last_known,
        )
    except Exception as exc:
        logger.error(f"Forecast failed for {product_id}: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Forecast generation failed: {str(exc)}",
        )

    forecast_points = [
        ForecastPoint(
            date=row["ds"],
            prophet_yhat=float(row["prophet_yhat"]),
            xgb_yhat=float(row["xgb_yhat"]),
            ensemble_yhat=float(row["ensemble_yhat"]),
            yhat_lower=float(row["yhat_lower"]),
            yhat_upper=float(row["yhat_upper"]),
        )
        for _, row in fc_df.iterrows()
    ]

    total_units = float(fc_df["ensemble_yhat"].sum())
    avg_daily = float(fc_df["ensemble_yhat"].mean())

    logger.info(
        f"Forecast generated | product={product_id} "
        f"horizon={request.horizon_days}d total={total_units:.1f}u"
    )

    return DemandForecastResponse(
        product_id=product_id,
        forecast_generated_at=datetime.utcnow(),
        horizon_days=request.horizon_days,
        forecast=forecast_points,
        total_predicted_units=round(total_units, 2),
        avg_daily_units=round(avg_daily, 2),
    )


@router.get(
    "/history/{product_id}",
    response_model=DemandHistoryResponse,
    summary="Get historical demand for a product",
    description="Returns aggregated daily demand history for a given product.",
)
async def get_demand_history(
    product_id: str,
    days: int = Query(default=90, ge=7, le=730, description="Number of historical days to return"),
    start_date: Optional[str] = Query(default=None, description="YYYY-MM-DD start date"),
    end_date: Optional[str] = Query(default=None, description="YYYY-MM-DD end date"),
):
    """Retrieve historical daily demand for a product."""
    product_id = product_id.upper()

    daily = _load_daily_demand()
    if daily is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Demand data not available. Run data generation first.",
        )

    df = daily[daily["product_id"] == product_id].copy()
    if df.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No demand history found for product '{product_id}'.",
        )

    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df = df.sort_values("transaction_date")

    # Apply date filters
    if start_date:
        df = df[df["transaction_date"] >= start_date]
    if end_date:
        df = df[df["transaction_date"] <= end_date]
    if not start_date and not end_date:
        df = df.tail(days)

    history_points = [
        DemandHistoryPoint(
            date=row["transaction_date"],
            daily_units=float(row["daily_units"]),
            daily_revenue=float(row.get("daily_revenue", 0)),
            promo_flag=bool(row.get("promo_flag", False)),
        )
        for _, row in df.iterrows()
    ]

    return DemandHistoryResponse(
        product_id=product_id,
        start_date=df["transaction_date"].min(),
        end_date=df["transaction_date"].max(),
        total_records=len(history_points),
        history=history_points,
        avg_daily_units=round(float(df["daily_units"].mean()), 2),
        total_units=round(float(df["daily_units"].sum()), 2),
        total_revenue=round(float(df.get("daily_revenue", pd.Series([0])).sum()), 2),
    )
