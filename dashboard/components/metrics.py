"""
dashboard/components/metrics.py
─────────────────────────────────
Reusable metric card and KPI row components for the Streamlit dashboard.
"""

from typing import List, Optional, Tuple

import streamlit as st


def metric_card(
    label: str,
    value: str,
    delta: Optional[str] = None,
    delta_positive: Optional[bool] = None,
    border_color: str = "#3b82f6",
    icon: str = "",
) -> None:
    """
    Render a styled metric card with optional delta indicator.

    Parameters
    ----------
    label           : Metric display name
    value           : Main metric value (pre-formatted string)
    delta           : Optional change string, e.g. "+12.3%"
    delta_positive  : True=green, False=red, None=neutral
    border_color    : Left border accent color
    icon            : Emoji icon prefix
    """
    if delta_positive is True:
        delta_color = "#34d399"
        delta_arrow = "▲"
    elif delta_positive is False:
        delta_color = "#f87171"
        delta_arrow = "▼"
    else:
        delta_color = "#94a3b8"
        delta_arrow = "●"

    delta_html = ""
    if delta:
        delta_html = f"""
        <div style="margin-top:4px; color:{delta_color}; font-size:0.85rem;">
            {delta_arrow} {delta}
        </div>
        """

    st.markdown(f"""
    <div class="metric-card" style="border-left-color:{border_color};">
        <div class="metric-label">{icon} {label}</div>
        <div class="metric-value">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='margin-bottom:0.5rem;'></div>", unsafe_allow_html=True)


def metric_row(
    metrics: List[Tuple],
    columns: Optional[int] = None,
) -> None:
    """
    Render a row of metric cards.

    Parameters
    ----------
    metrics : list of tuples: (label, value) or (label, value, delta, positive, color, icon)
    columns : number of columns (auto-detected from len(metrics) if None)
    """
    n = columns or len(metrics)
    cols = st.columns(n)

    for i, m in enumerate(metrics):
        with cols[i % n]:
            if len(m) == 2:
                metric_card(m[0], m[1])
            elif len(m) == 3:
                metric_card(m[0], m[1], m[2])
            elif len(m) == 4:
                metric_card(m[0], m[1], m[2], m[3])
            elif len(m) == 5:
                metric_card(m[0], m[1], m[2], m[3], m[4])
            elif len(m) >= 6:
                metric_card(m[0], m[1], m[2], m[3], m[4], m[5])


def section_header(title: str, subtitle: str = "") -> None:
    """Render a styled section header."""
    st.markdown(f"""
    <div class="section-header">
        {title}
        {"<div style='font-size:0.85rem; color:#64748b; font-weight:400; margin-top:2px;'>" + subtitle + "</div>" if subtitle else ""}
    </div>
    """, unsafe_allow_html=True)


def status_badge(status: str) -> str:
    """Return an HTML badge string for a given status."""
    mapping = {
        "OK": ("badge-ok", "✓ OK"),
        "Warning": ("badge-warning", "⚠ Warning"),
        "Critical": ("badge-critical", "✗ Critical"),
        "High": ("badge-critical", "🔴 High"),
        "Medium": ("badge-warning", "🟡 Medium"),
        "Low": ("badge-ok", "🟢 Low"),
    }
    cls, label = mapping.get(status, ("badge-ok", status))
    return f'<span class="{cls}">{label}</span>'


def data_unavailable_warning(message: str = "Data not available.") -> None:
    """Standard warning block when data files are missing."""
    st.warning(f"""
    ⚠️ **{message}**

    Please run the data generation and training pipeline:
    ```bash
    python generate_data.py
    python train.py
    ```
    """)


def info_box(title: str, content: str, color: str = "#1e40af") -> None:
    """Render an informational callout box."""
    st.markdown(f"""
    <div style="
        background: {color}22;
        border: 1px solid {color}55;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.75rem;
    ">
        <strong style="color:{color};">{title}</strong>
        <div style="color:#e2e8f0; font-size:0.9rem; margin-top:4px;">{content}</div>
    </div>
    """, unsafe_allow_html=True)
