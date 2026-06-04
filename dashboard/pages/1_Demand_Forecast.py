"""
dashboard/pages/1_Demand_Forecast.py
──────────────────────────────────────
Streamlit page: Demand Forecasting

Displays:
  - Product selector
  - Historical demand vs Prophet + XGBoost ensemble forecast
  - Forecast horizon slider
  - KPI summary (total units, peak day, avg daily)
  - Feature importance for the XGBoost component
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pickle
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.components.charts import forecast_chart, feature_importance_bar
from dashboard.components.metrics import section_header, data_unavailable_warning, info_box

st.set_page_config(page_title="Demand Forecast · NeuralRetail", page_icon="📈", layout="wide")

# ── Shared CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%); }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
.main .block-container { padding-top: 1.5rem; max-width: 1400px; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Data Loaders ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_daily_demand() -> pd.DataFrame:
    p = Path("data/processed/daily_demand.parquet")
    if p.exists():
        df = pd.read_parquet(p)
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])
        return df
    return pd.DataFrame()


@st.cache_data(ttl=300)
def load_products() -> pd.DataFrame:
    p = Path("data/raw/products.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_resource
def load_forecast_model(product_id: str):
    """Load a single ensemble model from disk."""
    path = Path(f"data/models/forecast_{product_id}.pkl")
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def get_trained_product_ids() -> list:
    """Return list of product IDs with trained forecast models."""
    return sorted([
        p.stem.replace("forecast_", "")
        for p in Path("data/models").glob("forecast_P*.pkl")
    ])


# ── Page ──────────────────────────────────────────────────────────────────────

st.markdown("## 📈 Demand Forecasting")
st.markdown("*Prophet + XGBoost ensemble forecasts per product*")

daily = load_daily_demand()
products = load_products()

if daily.empty:
    data_unavailable_warning("Demand data not found.")
    st.stop()

trained_ids = get_trained_product_ids()

# ── Controls ──────────────────────────────────────────────────────────────────
col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 1, 1])

with col_ctrl1:
    if trained_ids:
        product_id = st.selectbox(
            "Select Product",
            options=trained_ids,
            format_func=lambda pid: (
                f"{pid} – {products[products['product_id']==pid]['name'].values[0]}"
                if not products.empty and pid in products["product_id"].values
                else pid
            ),
        )
    else:
        # Fall back to products with most transactions
        top_prods = (
            daily.groupby("product_id")["daily_units"]
            .sum()
            .sort_values(ascending=False)
            .head(50)
            .index.tolist()
        )
        product_id = st.selectbox(
            "Select Product (no trained models – showing historical only)",
            options=top_prods,
        )

with col_ctrl2:
    horizon = st.slider("Forecast Horizon (days)", min_value=7, max_value=90, value=30, step=7)

with col_ctrl3:
    history_days = st.slider("History to Show (days)", min_value=30, max_value=365, value=180)

# ── Product Info ──────────────────────────────────────────────────────────────
if not products.empty:
    prod_row = products[products["product_id"] == product_id]
    if not prod_row.empty:
        p = prod_row.iloc[0]
        info_box(
            f"📦 {p['name']}",
            f"Category: <b>{p['category']}</b> &nbsp;|&nbsp; "
            f"Subcategory: <b>{p.get('subcategory','–')}</b> &nbsp;|&nbsp; "
            f"Price: <b>${p['unit_price']:.2f}</b> &nbsp;|&nbsp; "
            f"Lead Time: <b>{p['lead_time_days']} days</b>",
        )

# ── Load History ──────────────────────────────────────────────────────────────
prod_history = daily[daily["product_id"] == product_id].copy()
prod_history = prod_history.sort_values("transaction_date")
cutoff = prod_history["transaction_date"].max() - pd.Timedelta(days=history_days)
display_history = prod_history[prod_history["transaction_date"] >= cutoff].rename(
    columns={"transaction_date": "date"}
)

# ── Load Forecast ─────────────────────────────────────────────────────────────
forecast_df = pd.DataFrame()
model = load_forecast_model(product_id)

if model is not None:
    try:
        last_known = prod_history.tail(90)
        forecast_df = model.predict(horizon_days=horizon, last_known_df=last_known)
        forecast_df = forecast_df.rename(columns={"ds": "ds"})
    except Exception as e:
        st.warning(f"Forecast generation error: {e}")

# ── KPI Row ───────────────────────────────────────────────────────────────────
section_header("📊 Key Metrics")
k1, k2, k3, k4, k5 = st.columns(5)

avg_daily = display_history["daily_units"].mean() if not display_history.empty else 0
total_hist = display_history["daily_units"].sum() if not display_history.empty else 0

with k1:
    st.metric("Avg Daily Units (hist.)", f"{avg_daily:.1f}")
with k2:
    st.metric("Total Units (period)", f"{total_hist:,.0f}")
with k3:
    peak = display_history["daily_units"].max() if not display_history.empty else 0
    st.metric("Peak Day (units)", f"{peak:.0f}")

if not forecast_df.empty:
    with k4:
        st.metric("Forecast Total (units)", f"{forecast_df['ensemble_yhat'].sum():,.0f}")
    with k5:
        st.metric("Forecast Avg/Day", f"{forecast_df['ensemble_yhat'].mean():.1f}")

# ── Main Forecast Chart ───────────────────────────────────────────────────────
st.markdown("---")
section_header("📈 Forecast Chart")

fig = forecast_chart(
    history=display_history,
    forecast=forecast_df,
    title=f"Demand Forecast – {product_id} (next {horizon} days)",
    height=420,
)
st.plotly_chart(fig, use_container_width=True)

# ── Component Comparison ──────────────────────────────────────────────────────
if not forecast_df.empty and {"prophet_yhat", "xgb_yhat", "ensemble_yhat"}.issubset(forecast_df.columns):
    st.markdown("---")
    section_header("🔬 Model Component Breakdown")

    import plotly.graph_objects as go
    fig2 = go.Figure()
    colors = {"prophet_yhat": "#8b5cf6", "xgb_yhat": "#f59e0b", "ensemble_yhat": "#3b82f6"}
    names = {"prophet_yhat": "Prophet", "xgb_yhat": "XGBoost", "ensemble_yhat": "Ensemble"}
    widths = {"prophet_yhat": 1.5, "xgb_yhat": 1.5, "ensemble_yhat": 2.5}
    dashes = {"prophet_yhat": "dot", "xgb_yhat": "dot", "ensemble_yhat": "solid"}

    for col in ["prophet_yhat", "xgb_yhat", "ensemble_yhat"]:
        fig2.add_trace(go.Scatter(
            x=forecast_df["ds"],
            y=forecast_df[col],
            mode="lines",
            name=names[col],
            line=dict(color=colors[col], width=widths[col], dash=dashes[col]),
            hovertemplate=f"<b>{names[col]}</b><br>Date: %{{x|%Y-%m-%d}}<br>Units: %{{y:.1f}}<extra></extra>",
        ))

    fig2.update_layout(
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Date",
        yaxis_title="Daily Units",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── Forecast Table ────────────────────────────────────────────────────────────
if not forecast_df.empty:
    st.markdown("---")
    section_header("📋 Forecast Data Table")

    display_fc = forecast_df.copy()
    display_fc["ds"] = display_fc["ds"].dt.strftime("%Y-%m-%d")
    display_fc.columns = [
        c.replace("_yhat", "").replace("_", " ").title() for c in display_fc.columns
    ]

    st.dataframe(
        display_fc.style.background_gradient(
            subset=["Ensemble"], cmap="Blues"
        ).format("{:.1f}", subset=["Prophet", "Xgb", "Ensemble", "Yhat Lower", "Yhat Upper"]),
        use_container_width=True,
        height=300,
    )

    # Download button
    csv = forecast_df.to_csv(index=False)
    st.download_button(
        "⬇️ Download Forecast CSV",
        data=csv,
        file_name=f"forecast_{product_id}_{horizon}d.csv",
        mime="text/csv",
    )

# ── Feature Importance ────────────────────────────────────────────────────────
if model is not None and hasattr(model, "xgb") and model.xgb.is_fitted:
    st.markdown("---")
    section_header("🎯 XGBoost Feature Importance")
    fi = model.xgb.feature_importance()
    col_fi, col_info = st.columns([2, 1])
    with col_fi:
        st.plotly_chart(
            feature_importance_bar(fi, title="Top Features – XGBoost Demand Forecaster"),
            use_container_width=True,
        )
    with col_info:
        st.markdown("**Feature Descriptions**")
        feature_docs = {
            "lag_7d_sales": "Sales 7 days ago",
            "lag_30d_sales": "Sales 30 days ago",
            "rolling_mean_14d": "14-day rolling average",
            "rolling_std_7d": "7-day rolling std dev",
            "day_of_week": "Day of week (0=Mon)",
            "month": "Calendar month",
            "quarter": "Calendar quarter",
            "promo_flag": "Promotional period indicator",
        }
        for feat, desc in feature_docs.items():
            st.markdown(f"• **{feat}**: {desc}")
