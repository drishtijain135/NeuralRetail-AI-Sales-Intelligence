"""
dashboard/components/charts.py
────────────────────────────────
Reusable Plotly chart components for the NeuralRetail dashboard.
All charts use a consistent dark theme.
"""

from typing import List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Theme ─────────────────────────────────────────────────────────────────────
DARK_LAYOUT = dict(
    template="plotly_dark",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e2e8f0", size=12),
    margin=dict(l=20, r=20, t=40, b=20),
    hoverlabel=dict(bgcolor="#1e293b", font_color="#f1f5f9"),
)

COLOR_SEQ = [
    "#3b82f6", "#10b981", "#f59e0b", "#ef4444",
    "#8b5cf6", "#06b6d4", "#f97316", "#ec4899",
]


def _apply_dark(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(**DARK_LAYOUT, height=height)
    return fig


# ── Revenue Charts ────────────────────────────────────────────────────────────

def revenue_trend_chart(
    df: pd.DataFrame,
    date_col: str = "transaction_date",
    value_col: str = "total_amount",
    freq: str = "W",
    title: str = "Revenue Trend",
    height: int = 350,
) -> go.Figure:
    """Line chart of revenue aggregated by time frequency."""
    agg = (
        df.groupby(df[date_col].dt.to_period(freq))[value_col]
        .sum()
        .reset_index()
    )
    agg[date_col] = agg[date_col].astype(str)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=agg[date_col],
        y=agg[value_col],
        mode="lines+markers",
        line=dict(color="#3b82f6", width=2),
        marker=dict(size=4),
        fill="tozeroy",
        fillcolor="rgba(59,130,246,0.1)",
        name="Revenue",
        hovertemplate="<b>%{x}</b><br>Revenue: $%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Revenue ($)")
    return _apply_dark(fig, height)


def category_bar_chart(
    df: pd.DataFrame,
    category_col: str = "category",
    value_col: str = "total_amount",
    title: str = "Revenue by Category",
    top_n: int = 10,
    horizontal: bool = True,
    height: int = 350,
) -> go.Figure:
    """Bar chart of revenue by category."""
    agg = (
        df.groupby(category_col)[value_col]
        .sum()
        .sort_values(ascending=horizontal)
        .tail(top_n)
        .reset_index()
    )

    if horizontal:
        fig = px.bar(
            agg, x=value_col, y=category_col, orientation="h",
            color_discrete_sequence=COLOR_SEQ,
            labels={value_col: "Revenue ($)", category_col: ""},
            title=title,
        )
    else:
        fig = px.bar(
            agg, x=category_col, y=value_col,
            color_discrete_sequence=COLOR_SEQ,
            labels={value_col: "Revenue ($)", category_col: ""},
            title=title,
        )
    return _apply_dark(fig, height)


# ── Forecast Charts ───────────────────────────────────────────────────────────

def forecast_chart(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
    title: str = "Demand Forecast",
    height: int = 400,
) -> go.Figure:
    """
    Combined historical + forecast chart with confidence interval.

    history  : columns [date, daily_units]
    forecast : columns [ds, ensemble_yhat, yhat_lower, yhat_upper]
    """
    fig = go.Figure()

    # Historical
    if not history.empty:
        fig.add_trace(go.Scatter(
            x=history["date"] if "date" in history.columns else history.iloc[:, 0],
            y=history["daily_units"],
            mode="lines",
            name="Historical",
            line=dict(color="#94a3b8", width=1.5),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Units: %{y:.0f}<extra></extra>",
        ))

    # Confidence band
    if not forecast.empty:
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast["ds"], forecast["ds"][::-1]]),
            y=pd.concat([forecast["yhat_upper"], forecast["yhat_lower"][::-1]]),
            fill="toself",
            fillcolor="rgba(59,130,246,0.15)",
            line=dict(color="rgba(0,0,0,0)"),
            name="80% CI",
            showlegend=True,
            hoverinfo="skip",
        ))

        # Forecast line
        fig.add_trace(go.Scatter(
            x=forecast["ds"],
            y=forecast["ensemble_yhat"],
            mode="lines+markers",
            name="Forecast",
            line=dict(color="#3b82f6", width=2.5, dash="dash"),
            marker=dict(size=4),
            hovertemplate="<b>%{x|%Y-%m-%d}</b><br>Forecast: %{y:.1f} units<extra></extra>",
        ))

    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Daily Units")
    return _apply_dark(fig, height)


# ── Segmentation Charts ───────────────────────────────────────────────────────

def rfm_treemap(
    segment_df: pd.DataFrame,
    title: str = "Customer Segments (Revenue Share)",
    height: int = 400,
) -> go.Figure:
    """Treemap of customer segments sized by revenue."""
    fig = px.treemap(
        segment_df,
        path=["rfm_segment"],
        values="total_revenue",
        color="avg_rfm_score",
        color_continuous_scale="Blues",
        title=title,
        custom_data=["customer_count", "revenue_share_pct"],
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{label}</b><br>"
            "Revenue: $%{value:,.0f}<br>"
            "Customers: %{customdata[0]:,}<br>"
            "Share: %{customdata[1]:.1f}%<extra></extra>"
        )
    )
    return _apply_dark(fig, height)


def rfm_scatter(
    rfm_df: pd.DataFrame,
    x_col: str = "recency_days",
    y_col: str = "total_spend",
    color_col: str = "rfm_segment",
    size_col: str = "purchase_frequency",
    title: str = "RFM Customer Map",
    height: int = 450,
) -> go.Figure:
    """Scatter plot of customers in RFM space."""
    sample = rfm_df.sample(min(2000, len(rfm_df)), random_state=42)
    fig = px.scatter(
        sample,
        x=x_col,
        y=y_col,
        color=color_col,
        size=size_col,
        size_max=20,
        opacity=0.7,
        title=title,
        labels={
            x_col: "Recency (days)",
            y_col: "Total Spend ($)",
            size_col: "Purchase Frequency",
        },
        color_discrete_sequence=COLOR_SEQ,
    )
    return _apply_dark(fig, height)


def cluster_radar(
    cluster_centers: pd.DataFrame,
    features: List[str],
    title: str = "Cluster Profiles",
    height: int = 400,
) -> go.Figure:
    """Radar chart of KMeans cluster centers."""
    fig = go.Figure()
    colors = COLOR_SEQ

    for i, row in cluster_centers.iterrows():
        values = [row.get(f, 0) for f in features]
        # Normalize 0-1 per feature
        values_norm = values  # already expect normalized input

        fig.add_trace(go.Scatterpolar(
            r=values_norm + [values_norm[0]],
            theta=features + [features[0]],
            fill="toself",
            name=f"Cluster {int(row.get('cluster', i))}",
            fillcolor=f"rgba{tuple(int(colors[i % len(colors)].lstrip('#')[j:j+2], 16) for j in (0, 2, 4)) + (0.2,)}",
            line=dict(color=colors[i % len(colors)]),
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title=title,
    )
    return _apply_dark(fig, height)


# ── Churn Charts ──────────────────────────────────────────────────────────────

def churn_distribution(
    scores: pd.Series,
    threshold: float = 0.5,
    title: str = "Churn Probability Distribution",
    height: int = 320,
) -> go.Figure:
    """Histogram of churn probability scores with threshold line."""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=scores,
        nbinsx=50,
        marker_color="#3b82f6",
        opacity=0.8,
        name="All Customers",
        hovertemplate="Range: %{x}<br>Count: %{y}<extra></extra>",
    ))
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text=f"Threshold ({threshold})",
        annotation_font_color="#ef4444",
    )
    fig.update_layout(title=title, xaxis_title="Churn Probability", yaxis_title="Count")
    return _apply_dark(fig, height)


def churn_risk_gauge(
    at_risk_pct: float,
    title: str = "At-Risk Customer Rate",
    height: int = 280,
) -> go.Figure:
    """Gauge chart showing percentage of at-risk customers."""
    color = "#ef4444" if at_risk_pct > 30 else "#f59e0b" if at_risk_pct > 15 else "#10b981"
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=at_risk_pct,
        number={"suffix": "%", "font": {"color": color, "size": 36}},
        delta={"reference": 20, "relative": False},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#64748b"},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 15], "color": "#1e3a2f"},
                {"range": [15, 30], "color": "#3b2f0a"},
                {"range": [30, 100], "color": "#3b0a0a"},
            ],
            "threshold": {
                "line": {"color": "#f1f5f9", "width": 2},
                "thickness": 0.75,
                "value": 20,
            },
        },
        title={"text": title, "font": {"color": "#94a3b8"}},
    ))
    return _apply_dark(fig, height)


def feature_importance_bar(
    fi_df: pd.DataFrame,
    feature_col: str = "feature",
    importance_col: str = "importance",
    title: str = "Feature Importance",
    height: int = 320,
    top_n: int = 10,
) -> go.Figure:
    """Horizontal bar chart of model feature importances."""
    df = fi_df.head(top_n).sort_values(importance_col)
    fig = px.bar(
        df, x=importance_col, y=feature_col, orientation="h",
        color=importance_col,
        color_continuous_scale="Blues",
        title=title,
        labels={importance_col: "Importance", feature_col: "Feature"},
    )
    fig.update_coloraxes(showscale=False)
    return _apply_dark(fig, height)


# ── Inventory Charts ──────────────────────────────────────────────────────────

def inventory_status_donut(
    counts: dict,
    title: str = "Inventory Health",
    height: int = 300,
) -> go.Figure:
    """Donut chart for inventory status breakdown."""
    labels = ["OK", "Warning", "Critical"]
    values = [counts.get("ok", 0), counts.get("warning", 0), counts.get("critical_stockout", 0)]
    colors = ["#10b981", "#f59e0b", "#ef4444"]

    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.5,
        marker=dict(colors=colors),
        hovertemplate="<b>%{label}</b><br>Products: %{value}<br>Share: %{percent}<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        annotations=[dict(
            text=f"{sum(values)}<br><span style='font-size:12px'>Products</span>",
            x=0.5, y=0.5, font_size=18, showarrow=False,
            font_color="#f1f5f9",
        )],
    )
    return _apply_dark(fig, height)


def days_of_supply_histogram(
    df: pd.DataFrame,
    col: str = "days_of_supply",
    title: str = "Days of Supply Distribution",
    height: int = 300,
) -> go.Figure:
    """Histogram of days of supply (capped at 120 days)."""
    data = df[col].clip(upper=120)
    fig = px.histogram(
        data, nbins=40,
        color_discrete_sequence=["#8b5cf6"],
        title=title,
        labels={col: "Days of Supply", "count": "Products"},
    )
    fig.add_vline(x=7, line_dash="dot", line_color="#f59e0b", annotation_text="7-day warning")
    fig.add_vline(x=3, line_dash="dot", line_color="#ef4444", annotation_text="3-day critical")
    return _apply_dark(fig, height)
