"""
dashboard/pages/2_Customer_Segments.py
───────────────────────────────────────
Streamlit page: Customer Segmentation

Displays:
  - RFM segment treemap and summary table
  - KMeans cluster scatter plot
  - Individual segment drill-down
  - Customer search
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pickle
import pandas as pd
import streamlit as st

from dashboard.components.charts import rfm_treemap, rfm_scatter, cluster_radar
from dashboard.components.metrics import section_header, data_unavailable_warning, info_box
from app.ml.segmentation.rfm import run_rfm_analysis, rfm_segment_summary

st.set_page_config(page_title="Customer Segments · NeuralRetail", page_icon="👥", layout="wide")

st.markdown("""
<style>
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%); }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
.main .block-container { padding-top: 1.5rem; max-width: 1400px; }
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=300)
def load_rfm() -> pd.DataFrame:
    p = Path("data/processed/rfm_features.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_data(ttl=600)
def get_rfm_with_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    if rfm.empty:
        return rfm
    return run_rfm_analysis(rfm)


@st.cache_resource
def load_kmeans():
    path = Path("data/models/kmeans_segmentation.pkl")
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


# ── Page ──────────────────────────────────────────────────────────────────────
st.markdown("## 👥 Customer Segmentation")
st.markdown("*RFM Analysis + KMeans Clustering*")

rfm_raw = load_rfm()
if rfm_raw.empty:
    data_unavailable_warning("RFM features not found.")
    st.stop()

rfm_df = get_rfm_with_segments(rfm_raw)
kmeans = load_kmeans()

if kmeans is not None:
    rfm_df = kmeans.transform(rfm_df)

# ── KPIs ──────────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.metric("Total Customers", f"{len(rfm_df):,}")
with k2:
    st.metric("RFM Segments", str(rfm_df["rfm_segment"].nunique()))
with k3:
    champions = (rfm_df["rfm_segment"] == "Champions").sum()
    st.metric("Champions", f"{champions:,}", delta=f"{champions/len(rfm_df)*100:.1f}%")
with k4:
    at_risk = (rfm_df["rfm_segment"].isin(["At Risk", "Cannot Lose Them"])).sum()
    st.metric("At Risk / Cannot Lose", f"{at_risk:,}", delta=f"{at_risk/len(rfm_df)*100:.1f}%", delta_color="inverse")
with k5:
    avg_rfm = rfm_df["rfm_score"].mean()
    st.metric("Avg RFM Score", f"{avg_rfm:.1f} / 15")

st.markdown("---")

# ── Treemap + Summary ─────────────────────────────────────────────────────────
col_tree, col_table = st.columns([1.6, 1])

with col_tree:
    section_header("🗺️ Segment Treemap (by Revenue)")
    summary_df = rfm_segment_summary(rfm_df)
    fig_tree = rfm_treemap(summary_df, height=420)
    st.plotly_chart(fig_tree, use_container_width=True)

with col_table:
    section_header("📋 Segment Summary")
    display_summary = summary_df[[
        "rfm_segment", "customer_count", "avg_recency",
        "avg_frequency", "avg_monetary", "revenue_share_pct",
    ]].copy()
    display_summary.columns = ["Segment", "Customers", "Avg Recency", "Avg Freq", "Avg Spend ($)", "Rev Share (%)"]
    st.dataframe(
        display_summary.style
            .background_gradient(subset=["Rev Share (%)"], cmap="Blues")
            .format({"Avg Recency": "{:.0f}d", "Avg Freq": "{:.1f}", "Avg Spend ($)": "${:.0f}", "Rev Share (%)": "{:.1f}%"}),
        use_container_width=True,
        height=420,
    )

st.markdown("---")

# ── RFM Scatter ───────────────────────────────────────────────────────────────
section_header("🔵 Customer Map (Recency vs Spend)")
col_scatter, col_ctrl = st.columns([3, 1])

with col_ctrl:
    x_axis = st.selectbox("X Axis", ["recency_days", "purchase_frequency", "avg_order_value"], index=0)
    y_axis = st.selectbox("Y Axis", ["total_spend", "purchase_frequency", "avg_order_value"], index=0)
    color_by = st.selectbox("Color By", ["rfm_segment", "cluster_name"] if "cluster_name" in rfm_df.columns else ["rfm_segment"])
    size_by = st.selectbox("Size By", ["purchase_frequency", "avg_order_value", "rfm_score"])
    sample_n = st.slider("Sample Size", 500, min(5000, len(rfm_df)), 2000)

with col_scatter:
    fig_scatter = rfm_scatter(
        rfm_df.sample(sample_n, random_state=42),
        x_col=x_axis,
        y_col=y_axis,
        color_col=color_by,
        size_col=size_by,
        title=f"{y_axis.replace('_',' ').title()} vs {x_axis.replace('_',' ').title()}",
        height=420,
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# ── KMeans Cluster Profiles ───────────────────────────────────────────────────
if kmeans is not None and kmeans.cluster_centers_ is not None:
    st.markdown("---")
    section_header("🎯 KMeans Cluster Profiles")

    col_c1, col_c2 = st.columns(2)

    with col_c1:
        # Cluster stats
        cluster_stats = (
            rfm_df.groupby("cluster_name")[
                ["recency_days", "purchase_frequency", "avg_order_value", "total_spend"]
            ]
            .mean()
            .round(2)
            .reset_index()
        )
        cluster_stats.columns = ["Cluster", "Avg Recency (d)", "Avg Frequency", "Avg Order ($)", "Avg Total Spend ($)"]
        st.dataframe(cluster_stats, use_container_width=True)

    with col_c2:
        import plotly.express as px
        cluster_dist = rfm_df["cluster_name"].value_counts().reset_index()
        cluster_dist.columns = ["Cluster", "Count"]
        fig_bar = px.bar(
            cluster_dist, x="Cluster", y="Count",
            color="Cluster",
            template="plotly_dark",
            title="Customers per Cluster",
            color_discrete_sequence=["#3b82f6","#10b981","#f59e0b","#8b5cf6","#ef4444"],
        )
        fig_bar.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            height=320,
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# ── Segment Drill-down ────────────────────────────────────────────────────────
st.markdown("---")
section_header("🔍 Segment Drill-down")

seg_options = sorted(rfm_df["rfm_segment"].unique().tolist())
selected_seg = st.selectbox("Select Segment", seg_options)

seg_customers = rfm_df[rfm_df["rfm_segment"] == selected_seg].copy()

col_info, col_detail = st.columns([1, 2])
with col_info:
    from app.ml.segmentation.rfm import RFM_SEGMENT_MAP
    seg_meta = RFM_SEGMENT_MAP.get(selected_seg, {})
    st.markdown(f"""
    **{selected_seg}**

    {seg_meta.get('description', '')}

    | Metric | Value |
    |--------|-------|
    | Customers | {len(seg_customers):,} |
    | Avg Recency | {seg_customers['recency_days'].mean():.0f} days |
    | Avg Frequency | {seg_customers['purchase_frequency'].mean():.1f} orders |
    | Avg Spend | ${seg_customers['avg_order_value'].mean():.2f} |
    | Total Revenue | ${seg_customers['total_spend'].sum():,.0f} |
    """)

with col_detail:
    display_cols = ["customer_id", "recency_days", "purchase_frequency",
                    "avg_order_value", "total_spend", "rfm_score"]
    st.dataframe(
        seg_customers[display_cols].sort_values("total_spend", ascending=False).head(100),
        use_container_width=True,
        height=280,
    )

# ── Customer Search ───────────────────────────────────────────────────────────
st.markdown("---")
section_header("🔎 Customer Lookup")
search_id = st.text_input("Enter Customer ID (e.g. C000001)")
if search_id:
    cust = rfm_df[rfm_df["customer_id"].str.upper() == search_id.upper()]
    if cust.empty:
        st.warning(f"Customer '{search_id}' not found.")
    else:
        row = cust.iloc[0]
        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("RFM Segment", str(row.get("rfm_segment", "–")))
        col_b.metric("Recency", f"{row['recency_days']:.0f} days")
        col_c.metric("Frequency", f"{row['purchase_frequency']:.0f} orders")
        col_d.metric("Total Spend", f"${row['total_spend']:,.2f}")
