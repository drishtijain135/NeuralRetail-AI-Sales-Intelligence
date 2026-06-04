"""
app/ml/segmentation/rfm.py
───────────────────────────
RFM (Recency, Frequency, Monetary) analysis and segment labelling.
"""

from typing import Dict, List

import pandas as pd
import numpy as np

from app.core.logging import logger


# ── RFM Segment Labels ────────────────────────────────────────────────────────

RFM_SEGMENT_MAP: Dict[str, Dict] = {
    "Champions": {
        "r_min": 4, "r_max": 5, "fm_min": 4, "fm_max": 5,
        "color": "#2ecc71", "description": "Bought recently, buy often, spend most",
    },
    "Loyal Customers": {
        "r_min": 2, "r_max": 5, "fm_min": 3, "fm_max": 5,
        "color": "#3498db", "description": "Spend good money, buy regularly",
    },
    "Potential Loyalists": {
        "r_min": 3, "r_max": 5, "fm_min": 1, "fm_max": 3,
        "color": "#9b59b6", "description": "Recent customers, moderate spend",
    },
    "New Customers": {
        "r_min": 4, "r_max": 5, "fm_min": 0, "fm_max": 1,
        "color": "#1abc9c", "description": "Bought recently but not often",
    },
    "Promising": {
        "r_min": 3, "r_max": 4, "fm_min": 0, "fm_max": 1,
        "color": "#f39c12", "description": "Recent shoppers, low spend",
    },
    "Need Attention": {
        "r_min": 2, "r_max": 3, "fm_min": 2, "fm_max": 3,
        "color": "#e67e22", "description": "Above average recency and frequency",
    },
    "About to Sleep": {
        "r_min": 2, "r_max": 3, "fm_min": 0, "fm_max": 2,
        "color": "#e74c3c", "description": "Below average recency, low frequency",
    },
    "At Risk": {
        "r_min": 0, "r_max": 2, "fm_min": 2, "fm_max": 5,
        "color": "#c0392b", "description": "Spent big money, haven't bought recently",
    },
    "Cannot Lose Them": {
        "r_min": 0, "r_max": 1, "fm_min": 4, "fm_max": 5,
        "color": "#922b21", "description": "Made biggest purchases, haven't returned",
    },
    "Hibernating": {
        "r_min": 0, "r_max": 2, "fm_min": 0, "fm_max": 2,
        "color": "#7f8c8d", "description": "Low recency, low frequency",
    },
    "Lost": {
        "r_min": 0, "r_max": 1, "fm_min": 0, "fm_max": 2,
        "color": "#95a5a6", "description": "Lowest recency and frequency",
    },
}


def assign_rfm_segment(row: pd.Series) -> str:
    """Assign a named RFM segment based on R, F, M scores."""
    r = row["r_score"]
    fm = (row["f_score"] + row["m_score"]) / 2

    if r >= 4 and fm >= 4:
        return "Champions"
    if r >= 2 and fm >= 3:
        return "Loyal Customers"
    if r >= 3 and fm <= 3:
        return "Potential Loyalists"
    if r >= 4 and fm <= 1:
        return "New Customers"
    if r >= 3 and fm <= 1:
        return "Promising"
    if 2 <= r <= 3 and 2 <= fm <= 3:
        return "Need Attention"
    if 2 <= r <= 3 and fm <= 2:
        return "About to Sleep"
    if r <= 2 and fm >= 2:
        return "At Risk"
    if r <= 1 and fm >= 4:
        return "Cannot Lose Them"
    if r <= 2 and fm <= 2:
        return "Hibernating"
    return "Lost"


def run_rfm_analysis(rfm_features: pd.DataFrame) -> pd.DataFrame:
    """
    Apply segment labels to RFM feature DataFrame.

    Parameters
    ----------
    rfm_features : output of data_generator.compute_rfm_features()

    Returns
    -------
    DataFrame with added 'rfm_segment' and 'segment_color' columns.
    """
    logger.info("Running RFM segmentation...")

    df = rfm_features.copy()
    df["rfm_segment"] = df.apply(assign_rfm_segment, axis=1)
    df["segment_color"] = df["rfm_segment"].map(
        {k: v["color"] for k, v in RFM_SEGMENT_MAP.items()}
    )

    # Segment summary
    seg_counts = df["rfm_segment"].value_counts()
    logger.info(f"RFM segments:\n{seg_counts.to_string()}")

    return df


def rfm_segment_summary(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate statistics per RFM segment.
    Returns a summary DataFrame for dashboards.
    """
    summary = (
        rfm_df.groupby("rfm_segment")
        .agg(
            customer_count=("customer_id", "nunique"),
            avg_recency=("recency_days", "mean"),
            avg_frequency=("purchase_frequency", "mean"),
            avg_monetary=("avg_order_value", "mean"),
            total_revenue=("total_spend", "sum"),
            avg_rfm_score=("rfm_score", "mean"),
        )
        .round(2)
        .reset_index()
        .sort_values("total_revenue", ascending=False)
    )

    summary["revenue_share_pct"] = (
        summary["total_revenue"] / summary["total_revenue"].sum() * 100
    ).round(2)

    # Add color and description
    summary["color"] = summary["rfm_segment"].map(
        {k: v["color"] for k, v in RFM_SEGMENT_MAP.items()}
    )
    summary["description"] = summary["rfm_segment"].map(
        {k: v["description"] for k, v in RFM_SEGMENT_MAP.items()}
    )

    return summary
