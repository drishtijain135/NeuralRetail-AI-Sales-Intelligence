"""
app/api/routers/churn.py
─────────────────────────
FastAPI router for churn prediction endpoints.

Endpoints:
  POST /churn/predict       – Score a list of customers for churn risk
  GET  /churn/at-risk       – Return paginated at-risk customers
"""

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, status

from app.api.schemas.churn import (
    AtRiskCustomer,
    ChurnPredictRequest,
    ChurnPredictResponse,
    ChurnScore,
)
from app.core.config import settings
from app.core.logging import logger
from app.ml.churn.lgbm_classifier import ChurnClassifier, get_churn_model

router = APIRouter(prefix="/churn", tags=["Churn Prediction"])


def _load_churn_features() -> Optional[pd.DataFrame]:
    """Load precomputed churn features from disk."""
    paths = [
        settings.model_path.parent / "processed" / "churn_features.parquet",
        Path("data/processed/churn_features.parquet"),
    ]
    for p in paths:
        if p.exists():
            return pd.read_parquet(p)
    return None


def _load_rfm() -> Optional[pd.DataFrame]:
    paths = [
        settings.model_path.parent / "processed" / "rfm_features.parquet",
        Path("data/processed/rfm_features.parquet"),
    ]
    for p in paths:
        if p.exists():
            return pd.read_parquet(p)
    return None


@router.post(
    "/predict",
    response_model=ChurnPredictResponse,
    summary="Predict churn probability for customers",
    description="""
    Scores customers using a trained LightGBM classifier.
    Returns churn probability (0–1) and risk tier (Low / Medium / High)
    for each customer.

    If no customer_ids are provided, scores all available customers
    (capped at 10,000 per request).
    """,
)
async def predict_churn(request: ChurnPredictRequest):
    """Score customers for churn probability."""
    model = get_churn_model()
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Churn model not loaded. Run the training pipeline first.",
        )

    churn_df = _load_churn_features()
    if churn_df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Churn features not available. Run data generation first.",
        )

    # Filter to requested customers
    if request.customer_ids:
        churn_df = churn_df[churn_df["customer_id"].isin(request.customer_ids)]
        if churn_df.empty:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="None of the requested customer IDs found in churn features.",
            )
    else:
        # Cap at 10,000 per request
        churn_df = churn_df.head(10_000)

    # Override threshold if provided
    model.threshold = request.threshold

    try:
        scored = model.predict_with_score(churn_df)
    except Exception as exc:
        logger.error(f"Churn prediction failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(exc)}",
        )

    scores = [
        ChurnScore(
            customer_id=str(row["customer_id"]),
            churn_probability=float(row["churn_probability"]),
            is_at_risk=bool(row["is_at_risk"]),
            risk_tier=str(row["risk_tier"]),
        )
        for _, row in scored.iterrows()
    ]

    at_risk = int(scored["is_at_risk"].sum())
    rate = round(at_risk / max(len(scored), 1) * 100, 2)

    logger.info(
        f"Churn prediction | scored={len(scores):,} | "
        f"at_risk={at_risk} ({rate:.1f}%) | threshold={request.threshold}"
    )

    return ChurnPredictResponse(
        predicted_at=datetime.utcnow(),
        total_scored=len(scores),
        at_risk_count=at_risk,
        at_risk_rate_pct=rate,
        threshold_used=request.threshold,
        scores=scores,
    )


@router.get(
    "/at-risk",
    summary="Get at-risk customers",
    description="Returns paginated list of customers with high churn probability.",
)
async def get_at_risk_customers(
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    min_probability: float = Query(default=0.5, ge=0.0, le=1.0),
    sort_by: str = Query(default="churn_probability", description="churn_probability | total_spend"),
):
    """Retrieve paginated list of at-risk customers."""
    model = get_churn_model()
    churn_df = _load_churn_features()
    rfm_df = _load_rfm()

    if model is None or churn_df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model or features not available.",
        )

    scored = model.predict_with_score(churn_df)
    at_risk = scored[scored["churn_probability"] >= min_probability].copy()

    # Enrich with spend data from RFM
    if rfm_df is not None:
        at_risk = at_risk.merge(
            rfm_df[["customer_id", "total_spend", "purchase_frequency", "recency_days"]],
            on="customer_id",
            how="left",
        )
        # Also merge days_since_last_order from churn features
        at_risk = at_risk.merge(
            churn_df[["customer_id", "days_since_last_order"]],
            on="customer_id",
            how="left",
        )

    # Sort
    sort_col = sort_by if sort_by in at_risk.columns else "churn_probability"
    at_risk = at_risk.sort_values(sort_col, ascending=False)

    # Paginate
    total = len(at_risk)
    page = at_risk.iloc[offset: offset + limit]

    result = []
    for _, row in page.iterrows():
        result.append(AtRiskCustomer(
            customer_id=str(row["customer_id"]),
            churn_probability=float(row["churn_probability"]),
            risk_tier=str(row["risk_tier"]),
            days_since_last_order=float(row.get("days_since_last_order", 0)) or None,
            total_spend=float(row.get("total_spend", 0)) or None,
            purchase_frequency=int(row.get("purchase_frequency", 0)) or None,
        ))

    return {
        "total_at_risk": total,
        "min_probability": min_probability,
        "limit": limit,
        "offset": offset,
        "customers": [c.model_dump() for c in result],
    }
