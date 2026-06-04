"""
dashboard/pages/4_Inventory.py
────────────────────────────────
Streamlit page: Inventory Optimization

Displays:
  - Inventory health KPIs
  - Status donut + days-of-supply histogram
  - Reorder recommendations table
  - Category-level inventory breakdown
  - EOQ / Safety Stock / ROP explorer
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.charts import inventory_status_donut, days_of_supply_histogram
from dashboard.components.metrics import section_header, data_unavailable_warning, info_box, status_badge
from app.ml.inventory.optimizer import InventoryOptimizer

st.set_page_config(page_title="Inventory · NeuralRetail", page_icon="📦", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%); }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
.main .block-container { padding-top: 1.5rem; max-width: 1400px; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=300)
def load_products() -> pd.DataFrame:
    p = Path("data/raw/products.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_data(ttl=300)
def load_daily_demand() -> pd.DataFrame:
    p = Path("data/processed/daily_demand.parquet")
    if p.exists():
        df = pd.read_parquet(p)
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        return df
    return pd.DataFrame()


@st.cache_data(ttl=600)
def run_optimization(service_level: float = 0.95) -> pd.DataFrame:
    products = load_products()
    daily = load_daily_demand()
    if products.empty or daily.empty:
        return pd.DataFrame()
    optimizer = InventoryOptimizer(service_level=service_level)
    return optimizer.optimize_catalog(products, daily)


# ── Page ──────────────────────────────────────────────────────────────────────
st.markdown("## 📦 Inventory Optimization")
st.markdown("*EOQ · Safety Stock · Reorder Point · Stock-out Risk*")

products = load_products()
daily = load_daily_demand()

if products.empty or daily.empty:
    data_unavailable_warning("Product or demand data not found.")
    st.stop()

# ── Controls ──────────────────────────────────────────────────────────────────
col_ctrl1, col_ctrl2 = st.columns([1, 3])
with col_ctrl1:
    service_level = st.select_slider(
        "Service Level",
        options=[0.85, 0.90, 0.95, 0.99],
        value=0.95,
        format_func=lambda x: f"{x:.0%}",
    )
with col_ctrl2:
    category_filter = st.multiselect(
        "Filter by Category",
        options=sorted(products["category"].unique().tolist()),
        default=[],
        placeholder="All categories",
    )

optimized = run_optimization(service_level)

if not category_filter:
    display_opt = optimized.copy()
else:
    display_opt = optimized[optimized["category"].isin(category_filter)].copy()

# ── KPIs ──────────────────────────────────────────────────────────────────────
from app.ml.inventory.optimizer import InventoryOptimizer as _Opt
optimizer = _Opt(service_level=service_level)
summary = optimizer.inventory_summary(display_opt) if not display_opt.empty else {}

k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    st.metric("Total Products", f"{summary.get('total_products', 0):,}")
with k2:
    st.metric("Needs Reorder", f"{summary.get('needs_reorder', 0):,}",
              delta=f"{summary.get('reorder_rate_pct', 0):.1f}%", delta_color="inverse")
with k3:
    st.metric("🔴 Critical", f"{summary.get('critical_stockout', 0):,}", delta_color="inverse")
with k4:
    st.metric("🟡 Warning", f"{summary.get('warning', 0):,}", delta_color="inverse")
with k5:
    st.metric("Avg Days of Supply", f"{summary.get('avg_days_of_supply', 0):.1f}d")
with k6:
    inv_val = summary.get("total_inventory_value", 0)
    st.metric("Inventory Value (cost)", f"${inv_val:,.0f}")

st.markdown("---")

# ── Donut + Histogram ─────────────────────────────────────────────────────────
col_donut, col_hist = st.columns(2)

with col_donut:
    section_header("🍩 Inventory Health Status")
    if summary:
        fig_donut = inventory_status_donut(summary, height=320)
        st.plotly_chart(fig_donut, use_container_width=True)

with col_hist:
    section_header("📊 Days of Supply Distribution")
    if not display_opt.empty:
        fig_hist = days_of_supply_histogram(
            display_opt[display_opt["days_of_supply"] < float("inf")],
            height=320,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

st.markdown("---")

# ── Category Breakdown ────────────────────────────────────────────────────────
section_header("📂 Inventory by Category")

if not display_opt.empty:
    cat_stats = (
        display_opt.groupby("category")
        .agg(
            total_products=("product_id", "nunique"),
            needs_reorder=("needs_reorder", "sum"),
            critical=("stockout_risk", lambda x: (x == "Critical").sum()),
            avg_dos=("days_of_supply", lambda x: x[x < float("inf")].mean()),
            inventory_units=("current_stock", "sum"),
        )
        .round(1)
        .reset_index()
        .sort_values("needs_reorder", ascending=False)
    )

    col_cat_chart, col_cat_table = st.columns([1.5, 1])

    with col_cat_chart:
        fig_cat = px.bar(
            cat_stats, x="category", y="needs_reorder",
            color="critical",
            color_continuous_scale="Reds",
            template="plotly_dark",
            title="Products Needing Reorder by Category",
            labels={"needs_reorder": "Needs Reorder", "category": "Category", "critical": "Critical"},
        )
        fig_cat.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", height=340,
        )
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_cat_table:
        cat_stats.columns = ["Category", "Products", "Reorder", "Critical", "Avg DoS", "Stock Units"]
        st.dataframe(
            cat_stats.style.background_gradient(subset=["Reorder", "Critical"], cmap="Reds").format({"Avg DoS": "{:.0f}d"}),
            use_container_width=True,
            height=340,
        )

st.markdown("---")

# ── Reorder Recommendations ───────────────────────────────────────────────────
section_header("🚨 Reorder Recommendations")

if not display_opt.empty:
    reorder_df = optimizer.reorder_recommendations(display_opt)

    # Filters
    risk_filter = st.selectbox("Filter by Risk", ["All", "Critical", "Warning"], index=0)
    if risk_filter != "All":
        reorder_df = reorder_df[reorder_df["stockout_risk"] == risk_filter]

    if not reorder_df.empty:
        # Format for display
        show_cols = [c for c in [
            "product_id", "name", "category", "current_stock",
            "reorder_point_optimized", "safety_stock_optimized",
            "days_of_supply", "suggested_order_qty",
            "estimated_reorder_cost", "stockout_risk",
        ] if c in reorder_df.columns]

        styled_reorder = (
            reorder_df[show_cols]
            .style
            .applymap(
                lambda v: "color: #ef4444; font-weight:bold" if v == "Critical"
                else "color: #f59e0b;" if v == "Warning" else "",
                subset=["stockout_risk"],
            )
            .background_gradient(subset=["days_of_supply"], cmap="RdYlGn")
            .format({
                "current_stock": "{:,.0f}",
                "reorder_point_optimized": "{:,.0f}",
                "safety_stock_optimized": "{:,.0f}",
                "days_of_supply": "{:.1f}d",
                "suggested_order_qty": "{:,.0f}",
                "estimated_reorder_cost": "${:,.0f}",
            })
        )
        st.dataframe(styled_reorder, use_container_width=True, height=380)

        total_cost = reorder_df["estimated_reorder_cost"].sum()
        st.info(f"💰 **Total estimated reorder cost:** ${total_cost:,.0f} for {len(reorder_df)} products")

        csv = reorder_df[show_cols].to_csv(index=False)
        st.download_button(
            "⬇️ Download Reorder List",
            data=csv,
            file_name="reorder_recommendations.csv",
            mime="text/csv",
        )
    else:
        st.success("✅ No products currently require reordering.")

# ── EOQ Explorer ──────────────────────────────────────────────────────────────
st.markdown("---")
section_header("🔢 EOQ / Safety Stock / ROP Explorer")

with st.expander("📐 Calculate for a custom product", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        annual_demand = st.number_input("Annual Demand (units)", value=1000, min_value=1)
    with c2:
        ordering_cost = st.number_input("Ordering Cost ($)", value=50.0, min_value=0.01)
    with c3:
        unit_price = st.number_input("Unit Price ($)", value=25.0, min_value=0.01)
    with c4:
        holding_pct = st.slider("Holding Cost (%)", 10, 40, 25) / 100.0

    lead_time = st.slider("Lead Time (days)", 1, 60, 7)
    std_demand = st.number_input("Std Dev Daily Demand", value=5.0, min_value=0.01)
    svc_level = st.select_slider("Service Level", [0.85, 0.90, 0.95, 0.99], value=0.95)

    from app.ml.inventory.optimizer import (
        compute_eoq, compute_safety_stock, compute_reorder_point, compute_days_of_supply,
    )

    eoq = compute_eoq(annual_demand, ordering_cost, unit_price, holding_pct)
    ss = compute_safety_stock(annual_demand / 365, std_demand, lead_time, svc_level)
    rop = compute_reorder_point(annual_demand / 365, lead_time, ss)
    dos = compute_days_of_supply(eoq, annual_demand / 365)

    res1, res2, res3, res4 = st.columns(4)
    res1.metric("EOQ (units)", f"{eoq:,.0f}")
    res2.metric("Safety Stock", f"{ss:,.0f}")
    res3.metric("Reorder Point", f"{rop:,.0f}")
    res4.metric("Days of Supply (EOQ)", f"{dos:.0f}d")
