"""
dashboard/app.py
─────────────────
NeuralRetail Streamlit Dashboard – main entrypoint.

Configures page settings and renders the Executive Overview.
Sub-pages are in dashboard/pages/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.metrics import metric_card, metric_row
from dashboard.components.charts import revenue_trend_chart, category_bar_chart

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NeuralRetail – AI Sales Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://github.com/yourusername/neuralretail",
        "Report a bug": "https://github.com/yourusername/neuralretail/issues",
        "About": "NeuralRetail – AI-powered retail analytics platform",
    },
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    /* Main background */
    .main .block-container { padding-top: 1.5rem; max-width: 1400px; }

    /* Metric cards */
    .metric-card {
        background: #1e293b;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        border-left: 4px solid;
        transition: transform 0.2s;
    }
    .metric-card:hover { transform: translateY(-2px); }
    .metric-value { font-size: 2rem; font-weight: 700; color: #f1f5f9; }
    .metric-label { font-size: 0.85rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-delta-pos { color: #34d399; font-size: 0.9rem; }
    .metric-delta-neg { color: #f87171; font-size: 0.9rem; }

    /* Section headers */
    .section-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #f1f5f9;
        border-bottom: 2px solid #334155;
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
    }

    /* Status badges */
    .badge-ok { background: #166534; color: #86efac; padding: 2px 8px; border-radius: 9999px; font-size: 0.75rem; }
    .badge-warning { background: #713f12; color: #fde68a; padding: 2px 8px; border-radius: 9999px; font-size: 0.75rem; }
    .badge-critical { background: #7f1d1d; color: #fca5a5; padding: 2px 8px; border-radius: 9999px; font-size: 0.75rem; }

    /* Plotly charts dark background */
    .js-plotly-plot { border-radius: 12px; }

    /* Hide Streamlit default footer */
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Data Loaders (cached) ─────────────────────────────────────────────────────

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
    if p.exists():
        df = pd.read_parquet(p)
        df["signup_date"] = pd.to_datetime(df["signup_date"])
        return df
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_rfm() -> pd.DataFrame:
    p = Path("data/processed/rfm_features.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_data(ttl=300)
def load_churn_features() -> pd.DataFrame:
    p = Path("data/processed/churn_features.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_data(ttl=300)
def load_daily_demand() -> pd.DataFrame:
    p = Path("data/processed/daily_demand.parquet")
    if p.exists():
        df = pd.read_parquet(p)
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        return df
    return pd.DataFrame()


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 1rem 0;">
            <div style="font-size:2.5rem;">🧠</div>
            <div style="font-size:1.2rem; font-weight:700; color:#60a5fa;">NeuralRetail</div>
            <div style="font-size:0.75rem; color:#64748b;">AI Sales Intelligence</div>
        </div>
        <hr style="border-color:#334155;"/>
        """, unsafe_allow_html=True)

        st.markdown("**Navigation**")
        st.page_link("app.py", label="🏠 Executive Overview", icon="🏠")
        st.page_link("pages/1_Demand_Forecast.py", label="📈 Demand Forecast")
        st.page_link("pages/2_Customer_Segments.py", label="👥 Customer Segments")
        st.page_link("pages/3_Churn_Risk.py", label="⚠️ Churn Risk")
        st.page_link("pages/4_Inventory.py", label="📦 Inventory")
        st.page_link("pages/5_Revenue_Analytics.py", label="💰 Revenue Analytics")

        st.markdown("<hr style='border-color:#334155;'/>", unsafe_allow_html=True)

        # Data status
        st.markdown("**Data Status**")
        paths = {
            "Transactions": Path("data/raw/transactions.parquet"),
            "Products": Path("data/raw/products.parquet"),
            "Daily Demand": Path("data/processed/daily_demand.parquet"),
            "RFM Features": Path("data/processed/rfm_features.parquet"),
            "Churn Features": Path("data/processed/churn_features.parquet"),
        }
        for name, path in paths.items():
            icon = "🟢" if path.exists() else "🔴"
            st.markdown(f"{icon} {name}")

        st.markdown("<hr style='border-color:#334155;'/>", unsafe_allow_html=True)
        st.markdown(
            "<div style='font-size:0.7rem; color:#64748b; text-align:center;'>"
            "NeuralRetail v1.0.0<br/>© 2024 All rights reserved"
            "</div>",
            unsafe_allow_html=True,
        )


# ── Executive Overview ────────────────────────────────────────────────────────

def render_executive_overview():
    st.markdown("## 🏠 Executive Overview")
    st.markdown("*Real-time retail intelligence at a glance*")

    tx = load_transactions()
    products = load_products()
    customers = load_customers()

    if tx.empty:
        st.warning(
            "⚠️ No data found. Run `python generate_data.py` then `python train.py` to populate the dashboard.",
            icon="⚠️",
        )
        st.code("python generate_data.py\npython train.py", language="bash")
        return

    # ── KPIs ─────────────────────────────────────────────────────────────────
    # Last 30 days vs prior 30 days
    max_date = tx["transaction_date"].max()
    last_30 = tx[
        (tx["transaction_date"] >= max_date - pd.Timedelta(days=30))
        & ~tx["is_returned"]
    ]
    prior_30 = tx[
        (tx["transaction_date"] >= max_date - pd.Timedelta(days=60))
        & (tx["transaction_date"] < max_date - pd.Timedelta(days=30))
        & ~tx["is_returned"]
    ]

    def pct_change(curr, prev):
        if prev > 0:
            return round((curr - prev) / prev * 100, 1)
        return 0.0

    rev_curr = last_30["total_amount"].sum()
    rev_prev = prior_30["total_amount"].sum()
    ord_curr = last_30["transaction_id"].nunique()
    ord_prev = prior_30["transaction_id"].nunique()
    cust_curr = last_30["customer_id"].nunique()
    cust_prev = prior_30["customer_id"].nunique()
    aov_curr = rev_curr / max(ord_curr, 1)
    aov_prev = rev_prev / max(ord_prev, 1)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Revenue (30d)", f"${rev_curr:,.0f}",
            delta=f"{pct_change(rev_curr, rev_prev):+.1f}% vs prior 30d",
        )
    with col2:
        st.metric(
            "Orders (30d)", f"{ord_curr:,}",
            delta=f"{pct_change(ord_curr, ord_prev):+.1f}%",
        )
    with col3:
        st.metric(
            "Active Customers", f"{cust_curr:,}",
            delta=f"{pct_change(cust_curr, cust_prev):+.1f}%",
        )
    with col4:
        st.metric(
            "Avg Order Value", f"${aov_curr:,.2f}",
            delta=f"{pct_change(aov_curr, aov_prev):+.1f}%",
        )

    st.markdown("---")

    # ── Revenue Trend ─────────────────────────────────────────────────────────
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("#### 📈 Revenue Trend (Last 12 Months)")
        recent = tx[
            (tx["transaction_date"] >= max_date - pd.Timedelta(days=365))
            & ~tx["is_returned"]
        ].copy()
        monthly = (
            recent.groupby(recent["transaction_date"].dt.to_period("M"))["total_amount"]
            .sum()
            .reset_index()
        )
        monthly["transaction_date"] = monthly["transaction_date"].astype(str)

        fig = px.bar(
            monthly,
            x="transaction_date",
            y="total_amount",
            color_discrete_sequence=["#3b82f6"],
            template="plotly_dark",
            labels={"total_amount": "Revenue ($)", "transaction_date": "Month"},
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("#### 🛍️ Revenue by Category")
        if not products.empty:
            cat_df = tx[~tx["is_returned"]].merge(
                products[["product_id", "category"]], on="product_id", how="left"
            )
            cat_rev = (
                cat_df.groupby("category")["total_amount"]
                .sum()
                .sort_values(ascending=False)
                .head(8)
                .reset_index()
            )
            fig2 = px.pie(
                cat_rev,
                values="total_amount",
                names="category",
                hole=0.4,
                template="plotly_dark",
                color_discrete_sequence=px.colors.qualitative.Set3,
            )
            fig2.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                height=320,
                margin=dict(l=10, r=10, t=10, b=10),
                showlegend=True,
                legend=dict(font=dict(size=10)),
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── Additional KPIs ───────────────────────────────────────────────────────
    st.markdown("---")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 👥 Customer Stats")
        if not customers.empty:
            churned = customers["is_churned"].sum()
            churn_rate = churned / len(customers) * 100
            st.metric("Total Customers", f"{len(customers):,}")
            st.metric("Churned Customers", f"{churned:,}", delta=f"{churn_rate:.1f}% churn rate", delta_color="inverse")
            st.metric("Active (90d)", f"{cust_curr:,}")

    with col2:
        st.markdown("#### 📦 Product Stats")
        if not products.empty:
            st.metric("Total Products", f"{len(products):,}")
            st.metric("Categories", f"{products['category'].nunique()}")
            avg_price = products["unit_price"].mean()
            st.metric("Avg Unit Price", f"${avg_price:.2f}")

    with col3:
        st.markdown("#### 📊 Transaction Stats")
        st.metric("Total Transactions", f"{len(tx):,}")
        return_rate = tx["is_returned"].mean() * 100
        st.metric("Return Rate", f"{return_rate:.1f}%", delta_color="inverse")
        promo_rate = tx["promo_flag"].mean() * 100
        st.metric("Promo Transactions", f"{promo_rate:.1f}%")


# ── Main ──────────────────────────────────────────────────────────────────────

render_sidebar()
render_executive_overview()
