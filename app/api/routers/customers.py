"""
app/api/routers/customers.py
─────────────────────────────
FastAPI router for customer segmentation endpoints.

Endpoints:
  POST /customers/segment          – Segment customers using RFM + KMeans
  GET  /customers/{id}/profile     – Get full customer profile with segment info
"""

import pickle
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, status

from app.api.schemas.customers import (
    CustomerProfileResponse,
    CustomerSegment,
    SegmentRequest,
    SegmentResponse,
    SegmentSummary,
)
from app.core.config import settings
from app.core.logging import logger
from app.ml.segmentation.rfm import run_rfm_analysis, rfm_segment_summary
from app.ml.segmentation.kmeans import CustomerKMeans

router = APIRouter(prefix="/customers", tags=["Customer Segmentation"])


def _load_rfm() -> Optional[pd.DataFrame]:
    """Load RFM features from disk."""
    paths = [
        settings.model_path.parent / "processed" / "rfm_features.parquet",
        Path("data/processed/rfm_features.parquet"),
    ]
    for p in paths:
        if p.exists():
            return pd.read_parquet(p)
    return None


def _load_customers() -> Optional[pd.DataFrame]:
    """Load raw customer data from disk."""
    paths = [
        settings.model_path.parent.parent / "data" / "raw" / "customers.parquet",
        Path("data/raw/customers.parquet"),
    ]
    for p in paths:
        if p.exists():
            return pd.read_parquet(p)
    return None


def _load_kmeans() -> Optional[CustomerKMeans]:
    """Load trained KMeans model."""
    path = settings.model_path / "kmeans_segmentation.pkl"
    if path.exists():
        return CustomerKMeans.load(path)
    return None


@router.post(
    "/segment",
    response_model=SegmentResponse,
    summary="Segment customers using RFM + KMeans",
    description="""
    Applies RFM analysis (rule-based segments) and KMeans clustering
    to classify customers into behavioral groups.

    Returns segment summaries and optionally individual customer assignments.
    """,
)
async def segment_customers(
    request: SegmentRequest,
    include_customers: bool = Query(
        default=False, description="Include individual customer assignments in response"
    ),
):
    """Segment customers by RFM + KMeans clustering."""
    rfm_df = _load_rfm()
    if rfm_df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RFM features not available. Run data generation first.",
        )

    # Filter to requested customers
    if request.customer_ids:
        rfm_df = rfm_df[rfm_df["customer_id"].isin(request.customer_ids)]
        if rfm_df.empty:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="None of the requested customer IDs found.",
            )

    # ── RFM Analysis ─────────────────────────────────────────────────────────
    if request.use_rfm:
        rfm_df = run_rfm_analysis(rfm_df)
        summary_df = rfm_segment_summary(rfm_df)
    else:
        rfm_df["rfm_segment"] = "Uncategorized"
        rfm_df["segment_color"] = "#95a5a6"
        summary_df = pd.DataFrame({"rfm_segment": ["Uncategorized"], "customer_count": [len(rfm_df)]})

    # ── KMeans Clustering ─────────────────────────────────────────────────────
    kmeans = _load_kmeans()
    if kmeans is None:
        logger.warning("KMeans model not found – using RFM only.")
        rfm_df["cluster"] = -1
        rfm_df["cluster_name"] = "N/A"
    else:
        rfm_df = kmeans.transform(rfm_df)

    # ── Build segment summaries ───────────────────────────────────────────────
    segments = [
        SegmentSummary(
            segment_name=str(row.get("rfm_segment", "Unknown")),
            customer_count=int(row.get("customer_count", 0)),
            avg_recency=float(row.get("avg_recency", 0)),
            avg_frequency=float(row.get("avg_frequency", 0)),
            avg_monetary=float(row.get("avg_monetary", 0)),
            total_revenue=float(row.get("total_revenue", 0)),
            revenue_share_pct=float(row.get("revenue_share_pct", 0)),
            color=str(row.get("color", "#999")),
            description=str(row.get("description", "")),
        )
        for _, row in summary_df.iterrows()
    ]

    # ── Optional per-customer data ────────────────────────────────────────────
    customers = None
    if include_customers:
        customers = [
            CustomerSegment(
                customer_id=str(row["customer_id"]),
                rfm_segment=str(row.get("rfm_segment", "")),
                cluster=int(row.get("cluster", -1)) if row.get("cluster", -1) != -1 else None,
                cluster_name=str(row.get("cluster_name", "")),
                recency_days=float(row.get("recency_days", 0)),
                purchase_frequency=float(row.get("purchase_frequency", 0)),
                avg_order_value=float(row.get("avg_order_value", 0)),
                total_spend=float(row.get("total_spend", 0)),
                rfm_score=float(row.get("rfm_score", 0)),
                r_score=int(row.get("r_score", 0)),
                f_score=int(row.get("f_score", 0)),
                m_score=int(row.get("m_score", 0)),
            )
            for _, row in rfm_df.head(1000).iterrows()  # cap at 1000 in API response
        ]

    logger.info(f"Customer segmentation | {len(rfm_df):,} customers | {len(segments)} segments")

    return SegmentResponse(
        segmented_at=datetime.utcnow(),
        total_customers=len(rfm_df),
        segments=segments,
        customers=customers,
    )


@router.get(
    "/{customer_id}/profile",
    response_model=CustomerProfileResponse,
    summary="Get full customer profile",
    description="Returns demographics, RFM segment, cluster, and churn probability for a customer.",
)
async def get_customer_profile(customer_id: str):
    """Get enriched profile for a single customer."""
    customer_id = customer_id.upper()

    customers_df = _load_customers()
    rfm_df = _load_rfm()

    if customers_df is None or rfm_df is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Customer data not available. Run data generation first.",
        )

    # Look up customer
    cust = customers_df[customers_df["customer_id"] == customer_id]
    if cust.empty:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer '{customer_id}' not found.",
        )
    cust = cust.iloc[0]

    # Look up RFM
    rfm_row = rfm_df[rfm_df["customer_id"] == customer_id]
    rfm = rfm_row.iloc[0] if not rfm_row.empty else None

    # Apply RFM segment + KMeans
    rfm_segment = None
    cluster_name = None
    if rfm is not None:
        from app.ml.segmentation.rfm import assign_rfm_segment
        rfm_segment = assign_rfm_segment(rfm)
        kmeans = _load_kmeans()
        if kmeans is not None:
            cluster_arr = kmeans.predict(rfm_row)
            cluster_name = f"Cluster {cluster_arr[0]}"

    return CustomerProfileResponse(
        customer_id=customer_id,
        email=str(cust.get("email", "")) or None,
        age=int(cust.get("age", 0)) or None,
        gender=str(cust.get("gender", "")) or None,
        region=str(cust.get("region", "")) or None,
        signup_date=cust.get("signup_date"),
        rfm_segment=rfm_segment,
        cluster_name=cluster_name,
        recency_days=float(rfm["recency_days"]) if rfm is not None else None,
        purchase_frequency=float(rfm["purchase_frequency"]) if rfm is not None else None,
        avg_order_value=float(rfm["avg_order_value"]) if rfm is not None else None,
        total_spend=float(rfm["total_spend"]) if rfm is not None else None,
        rfm_score=float(rfm["rfm_score"]) if rfm is not None else None,
        churn_probability=float(cust.get("churn_probability", 0)) or None,
        is_churned=bool(cust.get("is_churned", False)),
        last_purchase_date=rfm["last_purchase"] if rfm is not None and "last_purchase" in rfm.index else None,
    )
