"""
dashboard/pages/3_Churn_Risk.py
─────────────────────────────────
Streamlit page: Churn Risk

Displays:
  - At-risk customer KPIs
  - Churn probability distribution
  - At-risk customers table with sortable columns
  - Feature importance for LightGBM
  - Risk tier breakdown
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import (
    churn_distribution,
    churn_risk_gauge,
    feature_importance_bar,
)
from dashboard.components.metrics import section_header, data_unavailable_warning, info_box

st.set_page_config(page_title="Churn Risk · NeuralRetail", page_icon="⚠️", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%); }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
.main .block-container { padding-top: 1.5rem; max-width: 1400px; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=300)
def load_churn_features() -> pd.DataFrame:
    p = Path("data/processed/churn_features.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_data(ttl=300)
def load_rfm() -> pd.DataFrame:
    p = Path("data/processed/rfm_features.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_resource
def load_churn_model():
    path = Path("data/models/churn_lgbm.pkl")
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


@st.cache_data(ttl=300)
def score_all_customers(_model, churn_df: pd.DataFrame) -> pd.DataFrame:
    """Score all customers and return enriched DataFrame."""
    if _model is None or churn_df.empty:
        return pd.DataFrame()
    try:
        scored = _model.predict_with_score(churn_df)
        return scored
    except Exception as e:
        st.error(f"Scoring error: {e}")
        return pd.DataFrame()


# ── Page ──────────────────────────────────────────────────────────────────────
st.markdown("## ⚠️ Churn Risk Prediction")
st.markdown("*LightGBM classifier – predict customer attrition before it happens*")

churn_df = load_churn_features()
rfm_df = load_rfm()
model = load_churn_model()

if churn_df.empty:
    data_unavailable_warning("Churn features not found.")
    st.stop()

if model is None:
    info_box("⚠️ Model Not Loaded",
             "Churn model not found. Showing rule-based risk scores instead. "
             "Run <code>python train.py</code> to train the LightGBM model.",
             color="#92400e")
    # Fallback: use days_since_last_order as proxy
    churn_df["churn_probability"] = (
        churn_df["days_since_last_order"].clip(0, 365) / 365
    ).round(4)
    churn_df["is_at_risk"] = churn_df["churn_probability"] >= 0.5
    churn_df["risk_tier"] = pd.cut(
        churn_df["churn_probability"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    ).astype(str)
    scored_df = churn_df[["customer_id", "churn_probability", "is_at_risk", "risk_tier"]].copy()
else:
    scored_df = score_all_customers(model, churn_df)

# Enrich with RFM data
if not rfm_df.empty and not scored_df.empty:
    scored_df = scored_df.merge(
        rfm_df[["customer_id", "total_spend", "purchase_frequency",
                "recency_days", "avg_order_value"]],
        on="customer_id", how="left",
    )
    scored_df = scored_df.merge(
        churn_df[["customer_id", "days_since_last_order", "refund_rate", "order_freq_trend"]],
        on="customer_id", how="left",
    )

# ── Threshold Control ─────────────────────────────────────────────────────────
threshold = st.sidebar.slider(
    "Risk Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05,
    help="Customers with churn probability above this threshold are flagged at-risk.",
)

# Re-apply threshold
if not scored_df.empty:
    scored_df["is_at_risk"] = scored_df["churn_probability"] >= threshold
    scored_df["risk_tier"] = pd.cut(
        scored_df["churn_probability"],
        bins=[0, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    ).astype(str)

# ── KPIs ──────────────────────────────────────────────────────────────────────
at_risk_df = scored_df[scored_df["is_at_risk"]] if not scored_df.empty else pd.DataFrame()
at_risk_count = len(at_risk_df)
total = len(scored_df)
at_risk_pct = at_risk_count / max(total, 1) * 100
high_risk = (scored_df["risk_tier"] == "High").sum() if not scored_df.empty else 0
med_risk = (scored_df["risk_tier"] == "Medium").sum() if not scored_df.empty else 0

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Total Customers", f"{total:,}")
with col2:
    st.metric("At Risk", f"{at_risk_count:,}", delta=f"{at_risk_pct:.1f}% rate", delta_color="inverse")
with col3:
    st.metric("🔴 High Risk", f"{high_risk:,}")
with col4:
    st.metric("🟡 Medium Risk", f"{med_risk:,}")
with col5:
    at_risk_revenue = at_risk_df["total_spend"].sum() if "total_spend" in at_risk_df.columns else 0
    st.metric("At-Risk Revenue Exposure", f"${at_risk_revenue:,.0f}")

st.markdown("---")

# ── Gauge + Distribution ──────────────────────────────────────────────────────
col_gauge, col_dist = st.columns([1, 2])

with col_gauge:
    section_header("📊 Churn Rate")
    fig_gauge = churn_risk_gauge(at_risk_pct, title="% Customers At Risk")
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_dist:
    section_header("📈 Probability Distribution")
    if not scored_df.empty:
        fig_dist = churn_distribution(
            scored_df["churn_probability"],
            threshold=threshold,
            title="Churn Probability Distribution",
        )
        st.plotly_chart(fig_dist, use_container_width=True)

st.markdown("---")

# ── Risk Tier Breakdown ────────────────────────────────────────────────────────
section_header("🎯 Risk Tier Breakdown")
col_tiers, col_scatter = st.columns([1, 2])

with col_tiers:
    if not scored_df.empty:
        tier_counts = scored_df["risk_tier"].value_counts().reset_index()
        tier_counts.columns = ["Risk Tier", "Count"]
        tier_colors = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"}
        fig_tier = px.bar(
            tier_counts, x="Risk Tier", y="Count",
            color="Risk Tier",
            color_discrete_map=tier_colors,
            template="plotly_dark",
            title="Customers by Risk Tier",
        )
        fig_tier.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            height=300,
            showlegend=False,
        )
        st.plotly_chart(fig_tier, use_container_width=True)

with col_scatter:
    if not scored_df.empty and "days_since_last_order" in scored_df.columns:
        sample = scored_df.sample(min(3000, len(scored_df)), random_state=42)
        fig_sc = px.scatter(
            sample,
            x="days_since_last_order",
            y="churn_probability",
            color="risk_tier",
            opacity=0.6,
            color_discrete_map={"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"},
            title="Churn Risk vs Days Since Last Order",
            template="plotly_dark",
            size_max=8,
            labels={"days_since_last_order": "Days Since Last Order", "churn_probability": "Churn Probability"},
        )
        fig_sc.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            height=300,
        )
        st.plotly_chart(fig_sc, use_container_width=True)

st.markdown("---")

# ── At-Risk Customers Table ───────────────────────────────────────────────────
section_header("🚨 At-Risk Customers", f"Threshold ≥ {threshold:.0%}")

sort_col = st.selectbox(
    "Sort by",
    ["churn_probability", "total_spend", "days_since_last_order"],
    index=0,
)

if not at_risk_df.empty:
    display_at_risk = at_risk_df.sort_values(sort_col, ascending=False).head(500)

    # Style the dataframe
    show_cols = [c for c in [
        "customer_id", "churn_probability", "risk_tier",
        "days_since_last_order", "total_spend", "purchase_frequency",
        "refund_rate", "order_freq_trend",
    ] if c in display_at_risk.columns]

    styled = (
        display_at_risk[show_cols]
        .style
        .background_gradient(subset=["churn_probability"], cmap="RdYlGn_r")
        .format({
            "churn_probability": "{:.1%}",
            "total_spend": "${:,.0f}",
            "days_since_last_order": "{:.0f}d",
            "refund_rate": "{:.1%}",
            "order_freq_trend": "{:+.0f}",
        })
    )
    st.dataframe(styled, use_container_width=True, height=380)

    csv = display_at_risk[show_cols].to_csv(index=False)
    st.download_button(
        "⬇️ Download At-Risk List",
        data=csv,
        file_name=f"churn_at_risk_t{threshold:.0%}.csv",
        mime="text/csv",
    )
else:
    st.info(f"No customers exceed the {threshold:.0%} threshold.")

# ── Feature Importance ────────────────────────────────────────────────────────
if model is not None and model.is_fitted:
    st.markdown("---")
    section_header("🎯 Model Feature Importance")
    col_fi, col_meta = st.columns([2, 1])
    with col_fi:
        fi = model.feature_importance()
        fig_fi = feature_importance_bar(fi, title="LightGBM Feature Importance – Churn Prediction")
        st.plotly_chart(fig_fi, use_container_width=True)
    with col_meta:
        st.markdown("**Model Metrics**")
        metrics = model.metrics_
        metric_display = {
            "ROC AUC": f"{metrics.get('roc_auc', 0):.4f}",
            "F1 Score": f"{metrics.get('f1', 0):.4f}",
            "Precision": f"{metrics.get('precision', 0):.4f}",
            "Recall": f"{metrics.get('recall', 0):.4f}",
            "Threshold": f"{metrics.get('threshold', 0.5):.2f}",
            "Train Size": f"{metrics.get('n_train', 0):,}",
        }
        for k, v in metric_display.items():
            st.markdown(f"**{k}:** {v}")
