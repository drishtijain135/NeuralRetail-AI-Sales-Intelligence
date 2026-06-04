"""
dashboard/pages/5_Revenue_Analytics.py
────────────────────────────────────────
Streamlit page: Revenue Analytics

Displays:
  - Revenue KPIs with period-over-period comparisons
  - Monthly revenue trend + YoY overlay
  - Revenue by category and channel
  - Top 10 products and customers
  - Cohort analysis (monthly)
  - Promo vs non-promo revenue split
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.components.charts import revenue_trend_chart, category_bar_chart
from dashboard.components.metrics import section_header, data_unavailable_warning

st.set_page_config(page_title="Revenue Analytics · NeuralRetail", page_icon="💰", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%); }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
.main .block-container { padding-top: 1.5rem; max-width: 1400px; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=300)
def load_transactions() -> pd.DataFrame:
    p = Path("data/raw/transactions.parquet")
    if p.exists():
        df = pd.read_parquet(p)
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        return df
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_products() -> pd.DataFrame:
    p = Path("data/raw/products.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_data(ttl=300)
def load_customers() -> pd.DataFrame:
    p = Path("data/raw/customers.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def pct_change(curr: float, prev: float) -> float:
    return round((curr - prev) / max(abs(prev), 1) * 100, 1)


def delta_str(val: float) -> str:
    return f"{val:+.1f}%" if val else "N/A"


# ── Page ──────────────────────────────────────────────────────────────────────
st.markdown("## 💰 Revenue Analytics")
st.markdown("*Deep-dive revenue intelligence with period-over-period benchmarking*")

tx_all = load_transactions()
products = load_products()
customers = load_customers()

if tx_all.empty:
    data_unavailable_warning("Transaction data not found.")
    st.stop()

# ── Period Selector ───────────────────────────────────────────────────────────
col_p1, col_p2, col_p3 = st.columns([1, 1, 2])
with col_p1:
    period = st.selectbox("Period", ["Last 30 Days", "Last 90 Days", "Last Year", "All Time"], index=1)
with col_p2:
    compare = st.checkbox("Compare to Previous Period", value=True)

# Resolve dates
max_date = tx_all["transaction_date"].max()
min_date = tx_all["transaction_date"].min()
period_map = {
    "Last 30 Days": timedelta(days=30),
    "Last 90 Days": timedelta(days=90),
    "Last Year": timedelta(days=365),
    "All Time": max_date - min_date,
}
delta = period_map[period]
end_date = max_date
start_date = max(end_date - delta, min_date)
prev_start = max(start_date - delta, min_date)
prev_end = start_date

# Filter
tx = tx_all[(tx_all["transaction_date"] >= start_date) & ~tx_all["is_returned"]].copy()
tx_prev = tx_all[
    (tx_all["transaction_date"] >= prev_start)
    & (tx_all["transaction_date"] < prev_end)
    & ~tx_all["is_returned"]
].copy()

# Merge category
if not products.empty:
    tx = tx.merge(products[["product_id", "category", "cost_price"]], on="product_id", how="left")
    tx_prev = tx_prev.merge(products[["product_id", "category", "cost_price"]], on="product_id", how="left")

# ── Compute KPIs ──────────────────────────────────────────────────────────────
rev = tx["total_amount"].sum()
orders = tx["transaction_id"].nunique()
cust_count = tx["customer_id"].nunique()
aov = rev / max(orders, 1)
units = tx["quantity"].sum()
cost = (tx["cost_price"].fillna(0) * tx["quantity"]).sum() if "cost_price" in tx.columns else rev * 0.62
gp = rev - cost
gm = gp / max(rev, 1) * 100

rev_p = tx_prev["total_amount"].sum()
ord_p = tx_prev["transaction_id"].nunique()
cst_p = tx_prev["customer_id"].nunique()
aov_p = rev_p / max(ord_p, 1)

# ── KPI Row ───────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    st.metric("Total Revenue", f"${rev:,.0f}", delta=delta_str(pct_change(rev, rev_p)) if compare else None)
with k2:
    st.metric("Total Orders", f"{orders:,}", delta=delta_str(pct_change(orders, ord_p)) if compare else None)
with k3:
    st.metric("Active Customers", f"{cust_count:,}", delta=delta_str(pct_change(cust_count, cst_p)) if compare else None)
with k4:
    st.metric("Avg Order Value", f"${aov:,.2f}", delta=delta_str(pct_change(aov, aov_p)) if compare else None)
with k5:
    st.metric("Gross Profit", f"${gp:,.0f}")
with k6:
    st.metric("Gross Margin", f"{gm:.1f}%")

st.markdown("---")

# ── Revenue Trend ─────────────────────────────────────────────────────────────
section_header("📈 Revenue Over Time")

freq = "W" if delta.days <= 90 else "ME" if delta.days <= 365 else "QE"
freq_label = {"W": "Weekly", "ME": "Monthly", "QE": "Quarterly"}.get(freq, "Monthly")

col_trend, col_channel = st.columns([2, 1])

with col_trend:
    fig_trend = revenue_trend_chart(
        tx, date_col="transaction_date", value_col="total_amount",
        freq=freq, title=f"{freq_label} Revenue – {period}", height=360,
    )
    if compare and not tx_prev.empty:
        # Overlay previous period
        agg_prev = (
            tx_prev.groupby(tx_prev["transaction_date"].dt.to_period(freq))["total_amount"]
            .sum().reset_index()
        )
        agg_prev["transaction_date"] = agg_prev["transaction_date"].astype(str)
        fig_trend.add_trace(go.Scatter(
            x=agg_prev["transaction_date"],
            y=agg_prev["total_amount"],
            mode="lines",
            name="Previous Period",
            line=dict(color="#94a3b8", width=1.5, dash="dot"),
            opacity=0.6,
        ))
    st.plotly_chart(fig_trend, use_container_width=True)

with col_channel:
    section_header("📡 Revenue by Channel")
    chan_rev = tx.groupby("channel")["total_amount"].sum().reset_index()
    fig_chan = px.pie(
        chan_rev, values="total_amount", names="channel",
        hole=0.4, template="plotly_dark",
        color_discrete_sequence=["#3b82f6","#10b981","#f59e0b","#8b5cf6"],
    )
    fig_chan.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        height=360, margin=dict(l=10, r=10, t=30, b=10),
    )
    st.plotly_chart(fig_chan, use_container_width=True)

st.markdown("---")

# ── Category + Promo ──────────────────────────────────────────────────────────
col_cat, col_promo = st.columns(2)

with col_cat:
    section_header("🛍️ Revenue by Category")
    if "category" in tx.columns:
        fig_cat = category_bar_chart(tx, "category", "total_amount", top_n=8, height=360)
        st.plotly_chart(fig_cat, use_container_width=True)

with col_promo:
    section_header("🏷️ Promo vs Non-Promo")
    promo_split = tx.groupby("promo_flag")["total_amount"].sum().reset_index()
    promo_split["promo_flag"] = promo_split["promo_flag"].map({True: "Promo", False: "Regular"})
    fig_promo = px.bar(
        promo_split, x="promo_flag", y="total_amount",
        color="promo_flag",
        color_discrete_map={"Promo": "#f59e0b", "Regular": "#3b82f6"},
        template="plotly_dark",
        title="Revenue: Promotional vs Regular",
        labels={"total_amount": "Revenue ($)", "promo_flag": ""},
    )
    fig_promo.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=360, showlegend=False,
    )
    st.plotly_chart(fig_promo, use_container_width=True)

st.markdown("---")

# ── Top Products + Customers ──────────────────────────────────────────────────
col_top_prod, col_top_cust = st.columns(2)

with col_top_prod:
    section_header("🏆 Top 10 Products")
    top_prods = (
        tx.groupby("product_id")
        .agg(revenue=("total_amount", "sum"), orders=("transaction_id", "nunique"), units=("quantity", "sum"))
        .reset_index().sort_values("revenue", ascending=False).head(10).round(2)
    )
    if not products.empty:
        top_prods = top_prods.merge(products[["product_id", "name", "category"]], on="product_id", how="left")

    st.dataframe(
        top_prods.style.background_gradient(subset=["revenue"], cmap="Blues")
            .format({"revenue": "${:,.0f}", "units": "{:,}"}),
        use_container_width=True, height=340,
    )

with col_top_cust:
    section_header("👑 Top 10 Customers")
    top_custs = (
        tx.groupby("customer_id")
        .agg(revenue=("total_amount", "sum"), orders=("transaction_id", "nunique"))
        .reset_index().sort_values("revenue", ascending=False).head(10).round(2)
    )
    st.dataframe(
        top_custs.style.background_gradient(subset=["revenue"], cmap="Greens")
            .format({"revenue": "${:,.0f}"}),
        use_container_width=True, height=340,
    )

st.markdown("---")

# ── Monthly Cohort ────────────────────────────────────────────────────────────
section_header("📅 Monthly Revenue Cohort")

if not customers.empty:
    tx_cohort = tx.merge(
        customers[["customer_id", "signup_date"]], on="customer_id", how="left"
    )
    tx_cohort["signup_month"] = pd.to_datetime(tx_cohort["signup_date"]).dt.to_period("M").astype(str)
    tx_cohort["tx_month"] = tx_cohort["transaction_date"].dt.to_period("M").astype(str)

    cohort_rev = (
        tx_cohort.groupby(["signup_month", "tx_month"])["total_amount"]
        .sum()
        .reset_index()
        .sort_values("signup_month")
    )
    # Pivot for heatmap
    cohort_pivot = cohort_rev.pivot(index="signup_month", columns="tx_month", values="total_amount").fillna(0)
    cohort_pivot = cohort_pivot.iloc[-12:, -12:]  # Last 12 months

    fig_cohort = px.imshow(
        cohort_pivot,
        color_continuous_scale="Blues",
        template="plotly_dark",
        title="Revenue Cohort Heatmap (Signup Month vs Transaction Month)",
        labels=dict(x="Transaction Month", y="Signup Cohort", color="Revenue ($)"),
    )
    fig_cohort.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=420,
    )
    st.plotly_chart(fig_cohort, use_container_width=True)
