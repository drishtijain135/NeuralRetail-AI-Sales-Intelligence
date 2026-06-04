"""
app/ml/inventory/optimizer.py
───────────────────────────────
Inventory optimization calculations:
  - Economic Order Quantity (EOQ)
  - Safety Stock
  - Reorder Point (ROP)
  - Stock-out risk assessment
  - Days of Supply
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from app.core.logging import logger


# ── EOQ Formula ──────────────────────────────────────────────────────────────

def compute_eoq(
    annual_demand: float,
    ordering_cost: float,
    unit_price: float,
    holding_cost_pct: float = 0.25,
) -> float:
    """
    Economic Order Quantity (Wilson formula).

    EOQ = sqrt(2 * D * S / H)
      D = annual demand (units)
      S = ordering / setup cost per order
      H = holding cost per unit per year = unit_price * holding_cost_pct

    Returns optimal order quantity in units.
    """
    if annual_demand <= 0 or ordering_cost <= 0 or unit_price <= 0:
        return 0.0
    H = unit_price * holding_cost_pct
    eoq = np.sqrt((2 * annual_demand * ordering_cost) / H)
    return round(float(eoq), 2)


# ── Safety Stock ─────────────────────────────────────────────────────────────

def compute_safety_stock(
    avg_daily_demand: float,
    std_daily_demand: float,
    lead_time_days: float,
    service_level: float = 0.95,
) -> float:
    """
    Safety Stock using the service-level / z-score approach.

    SS = Z * sqrt(LT) * σ_demand
      Z          = service level z-score (e.g. 1.645 for 95%)
      LT         = lead time in days
      σ_demand   = std dev of daily demand

    Returns safety stock in units.
    """
    from scipy.stats import norm
    z = norm.ppf(service_level)
    ss = z * np.sqrt(lead_time_days) * std_daily_demand
    return max(0.0, round(float(ss), 2))


# ── Reorder Point ─────────────────────────────────────────────────────────────

def compute_reorder_point(
    avg_daily_demand: float,
    lead_time_days: float,
    safety_stock: float,
) -> float:
    """
    Reorder Point = Average demand during lead time + Safety Stock.

    ROP = (avg_daily_demand * lead_time_days) + safety_stock
    """
    rop = (avg_daily_demand * lead_time_days) + safety_stock
    return max(0.0, round(float(rop), 2))


# ── Days of Supply ────────────────────────────────────────────────────────────

def compute_days_of_supply(
    current_stock: float,
    avg_daily_demand: float,
) -> float:
    """How many days current stock will last at average demand."""
    if avg_daily_demand <= 0:
        return float("inf")
    return round(current_stock / avg_daily_demand, 1)


# ── Inventory Optimizer ───────────────────────────────────────────────────────

class InventoryOptimizer:
    """
    Computes optimal inventory parameters for a product catalog
    using demand history and product metadata.
    """

    def __init__(self, service_level: float = 0.95):
        self.service_level = service_level

    def optimize_catalog(
        self,
        products: pd.DataFrame,
        daily_demand: pd.DataFrame,
        lookback_days: int = 90,
    ) -> pd.DataFrame:
        """
        Compute EOQ, Safety Stock, ROP, and Days of Supply for all products.

        Parameters
        ----------
        products     : product catalog DataFrame
        daily_demand : aggregated daily demand per product
        lookback_days: days of history to use for demand stats

        Returns
        -------
        products DataFrame with added inventory columns.
        """
        logger.info("Running inventory optimization for all products...")

        # Recent demand stats per product
        cutoff = daily_demand["transaction_date"].max() - pd.Timedelta(days=lookback_days)
        recent = daily_demand[daily_demand["transaction_date"] >= cutoff].copy()

        demand_stats = (
            recent.groupby("product_id")["daily_units"]
            .agg(
                avg_daily_demand="mean",
                std_daily_demand="std",
                total_units="sum",
            )
            .reset_index()
            .fillna(0)
        )
        demand_stats["annual_demand"] = demand_stats["avg_daily_demand"] * 365

        # Merge with products
        df = products.merge(demand_stats, on="product_id", how="left").fillna(0)

        # Compute metrics
        df["eoq_optimized"] = df.apply(
            lambda r: compute_eoq(
                annual_demand=r["annual_demand"],
                ordering_cost=r.get("ordering_cost", 50.0),
                unit_price=r["unit_price"],
                holding_cost_pct=r.get("holding_cost_pct", 0.25),
            ),
            axis=1,
        )
        df["safety_stock_optimized"] = df.apply(
            lambda r: compute_safety_stock(
                avg_daily_demand=r["avg_daily_demand"],
                std_daily_demand=r["std_daily_demand"],
                lead_time_days=r["lead_time_days"],
                service_level=self.service_level,
            ),
            axis=1,
        )
        df["reorder_point_optimized"] = df.apply(
            lambda r: compute_reorder_point(
                avg_daily_demand=r["avg_daily_demand"],
                lead_time_days=r["lead_time_days"],
                safety_stock=r["safety_stock_optimized"],
            ),
            axis=1,
        )
        df["days_of_supply"] = df.apply(
            lambda r: compute_days_of_supply(
                current_stock=r.get("current_stock", 0),
                avg_daily_demand=r["avg_daily_demand"],
            ),
            axis=1,
        )

        # Risk flags
        df["needs_reorder"] = df["current_stock"] <= df["reorder_point_optimized"]
        df["stockout_risk"] = df.apply(
            lambda r: "Critical" if r["current_stock"] <= r["safety_stock_optimized"]
            else ("Warning" if r["needs_reorder"] else "OK"),
            axis=1,
        )

        logger.info(
            f"Inventory optimization complete | "
            f"needs_reorder={df['needs_reorder'].sum()} products | "
            f"critical={( df['stockout_risk']=='Critical').sum()} products"
        )
        return df

    def reorder_recommendations(
        self, optimized_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Return products that need reordering, sorted by urgency.
        """
        reorder = optimized_df[optimized_df["needs_reorder"]].copy()
        reorder = reorder.sort_values("days_of_supply")
        reorder["suggested_order_qty"] = reorder["eoq_optimized"].clip(lower=1)
        reorder["estimated_reorder_cost"] = (
            reorder["suggested_order_qty"] * reorder["cost_price"]
        ).round(2)

        cols = [
            "product_id", "name", "category", "current_stock",
            "reorder_point_optimized", "safety_stock_optimized",
            "days_of_supply", "suggested_order_qty",
            "estimated_reorder_cost", "stockout_risk",
        ]
        available_cols = [c for c in cols if c in reorder.columns]
        return reorder[available_cols].reset_index(drop=True)

    def inventory_summary(self, optimized_df: pd.DataFrame) -> Dict:
        """High-level inventory health summary for dashboards."""
        total = len(optimized_df)
        needs_reorder = int(optimized_df["needs_reorder"].sum())
        critical = int((optimized_df["stockout_risk"] == "Critical").sum())
        warning = int((optimized_df["stockout_risk"] == "Warning").sum())
        ok = int((optimized_df["stockout_risk"] == "OK").sum())
        total_inventory_value = float(
            (optimized_df["current_stock"] * optimized_df.get("cost_price", 0)).sum()
        )
        avg_dos = float(
            optimized_df.loc[
                optimized_df["days_of_supply"] < float("inf"), "days_of_supply"
            ].mean()
        )

        return {
            "total_products": total,
            "needs_reorder": needs_reorder,
            "critical_stockout": critical,
            "warning": warning,
            "ok": ok,
            "total_inventory_value": round(total_inventory_value, 2),
            "avg_days_of_supply": round(avg_dos, 1),
            "reorder_rate_pct": round(needs_reorder / max(total, 1) * 100, 2),
        }
