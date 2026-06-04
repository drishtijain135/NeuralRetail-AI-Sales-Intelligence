"""
app/utils/data_generator.py
────────────────────────────
Generates realistic synthetic retail data with:
  • 50,000 customers with demographics
  • 2,000 products across categories
  • 500,000 transactions with seasonality, promotions, churn patterns
  • Inventory fluctuations and stock-out events
"""

import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm

from app.core.config import settings
from app.core.logging import logger

fake = Faker()
rng = np.random.default_rng(settings.RANDOM_SEED)
random.seed(settings.RANDOM_SEED)


# ── Constants ────────────────────────────────────────────────────────────────
CATEGORIES = {
    "Electronics": ["Smartphones", "Laptops", "Tablets", "Accessories", "Audio"],
    "Clothing": ["Men's Wear", "Women's Wear", "Kids", "Sportswear", "Footwear"],
    "Home & Garden": ["Furniture", "Decor", "Kitchen", "Garden", "Bedding"],
    "Food & Beverage": ["Snacks", "Beverages", "Organic", "Frozen", "Dairy"],
    "Health & Beauty": ["Skincare", "Haircare", "Supplements", "Fitness", "Personal Care"],
    "Books & Media": ["Books", "Music", "Movies", "Games", "Software"],
    "Sports": ["Outdoor", "Gym Equipment", "Team Sports", "Water Sports", "Cycling"],
    "Toys": ["Action Figures", "Educational", "Board Games", "Outdoor Toys", "Dolls"],
}

CHANNELS = ["online", "mobile", "store", "marketplace"]
REGIONS = ["North", "South", "East", "West", "Central"]
PROMO_SEASONS = {
    1: 0.1,   # January – low
    2: 0.1,
    3: 0.15,
    4: 0.2,   # Spring sale
    5: 0.15,
    6: 0.2,   # Mid-year
    7: 0.15,
    8: 0.2,
    9: 0.25,
    10: 0.25,
    11: 0.5,  # Black Friday / Diwali
    12: 0.6,  # Christmas / year-end
}


def _seasonal_multiplier(date: datetime) -> float:
    """Return a sales multiplier based on month and day-of-week."""
    month_mult = {
        1: 0.7, 2: 0.75, 3: 0.9, 4: 1.1, 5: 1.0, 6: 1.05,
        7: 0.95, 8: 1.0, 9: 1.05, 10: 1.1, 11: 1.4, 12: 1.5,
    }
    dow_mult = {0: 0.9, 1: 0.85, 2: 0.9, 3: 0.95, 4: 1.1, 5: 1.3, 6: 1.2}
    return month_mult[date.month] * dow_mult[date.weekday()]


def generate_products(n: int = 2000) -> pd.DataFrame:
    """Generate synthetic product catalog."""
    logger.info(f"Generating {n} products...")
    records = []
    prod_id = 0
    cat_items = list(CATEGORIES.items())

    for i in range(n):
        category, subcats = random.choice(cat_items)
        subcategory = random.choice(subcats)
        unit_price = round(rng.lognormal(mean=3.5, sigma=1.2), 2)
        unit_price = min(max(unit_price, 2.0), 2000.0)
        cost_price = round(unit_price * rng.uniform(0.4, 0.75), 2)

        records.append({
            "product_id": f"P{i+1:05d}",
            "sku": f"SKU-{category[:3].upper()}-{i+1:05d}",
            "name": f"{subcategory} Product {i+1}",
            "category": category,
            "subcategory": subcategory,
            "unit_price": unit_price,
            "cost_price": cost_price,
            "lead_time_days": int(rng.integers(2, 21)),
            "annual_demand_units": int(rng.integers(50, 5000)),
            "holding_cost_pct": round(rng.uniform(0.15, 0.30), 3),
            "ordering_cost": round(rng.uniform(20, 200), 2),
        })

    df = pd.DataFrame(records)
    # Compute EOQ: sqrt(2DS/H) where D=annual demand, S=ordering cost, H=holding cost
    df["eoq"] = np.sqrt(
        2 * df["annual_demand_units"] * df["ordering_cost"]
        / (df["unit_price"] * df["holding_cost_pct"])
    ).round(0)
    df["safety_stock"] = (df["annual_demand_units"] / 365 * df["lead_time_days"] * 0.5).round(0).astype(int)
    df["reorder_point"] = (df["annual_demand_units"] / 365 * df["lead_time_days"] + df["safety_stock"]).round(0).astype(int)
    df["current_stock"] = rng.integers(0, df["eoq"].clip(upper=500).astype(int) + 1)

    logger.info("Products generated.")
    return df


def generate_customers(n: int = 50_000) -> pd.DataFrame:
    """Generate synthetic customer profiles."""
    logger.info(f"Generating {n} customers...")

    genders = rng.choice(["M", "F", "Other"], size=n, p=[0.48, 0.48, 0.04])
    ages = rng.integers(18, 75, size=n)
    regions = rng.choice(REGIONS, size=n)
    signup_dates = [
        datetime(2019, 1, 1) + timedelta(days=int(d))
        for d in rng.integers(0, 1095, size=n)  # 3 years of signups
    ]
    # Churn events: ~20% of customers churn
    is_churned = rng.random(n) < 0.20

    df = pd.DataFrame({
        "customer_id": [f"C{i+1:06d}" for i in range(n)],
        "email": [fake.email() for _ in range(n)],
        "age": ages,
        "gender": genders,
        "region": regions,
        "signup_date": signup_dates,
        "is_churned": is_churned,
        "churn_probability": np.where(is_churned, rng.uniform(0.7, 1.0, n), rng.uniform(0.0, 0.4, n)),
    })

    logger.info("Customers generated.")
    return df


def generate_transactions(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    n: int = 500_000,
    start_date: str = "2021-01-01",
    end_date: str = "2024-12-31",
) -> pd.DataFrame:
    """
    Generate synthetic transaction records with:
    - Seasonality effects
    - Promotional flags
    - Churn patterns (churned customers stop buying)
    - Repeat purchase behavior
    """
    logger.info(f"Generating {n} transactions...")

    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    total_days = (end - start).days

    customer_ids = customers["customer_id"].values
    product_ids = products["product_id"].values
    prices = dict(zip(products["product_id"], products["unit_price"]))

    # Active customers (non-churned have more transactions)
    churned_mask = customers["is_churned"].values
    churn_date_offset = rng.integers(
        int(total_days * 0.3), int(total_days * 0.9), size=len(customers)
    )
    churn_dates = {
        cid: start + timedelta(days=int(off))
        for cid, off, churned in zip(customer_ids, churn_date_offset, churned_mask)
        if churned
    }

    records = []
    batch_size = 10_000

    for batch_start in tqdm(range(0, n, batch_size), desc="Generating transactions"):
        batch_n = min(batch_size, n - batch_start)

        # Sample transaction dates with seasonal weighting
        day_offsets = rng.integers(0, total_days, size=batch_n)
        dates = [start + timedelta(days=int(d)) for d in day_offsets]

        # Sample customers (active buyers oversampled)
        cust_sample = rng.choice(customer_ids, size=batch_n)

        # Sample products (power-law: some products sell much more)
        product_weights = rng.power(0.3, size=len(product_ids))
        product_weights /= product_weights.sum()
        prod_sample = rng.choice(product_ids, size=batch_n, p=product_weights)

        for j in range(batch_n):
            date = dates[j]
            cust_id = cust_sample[j]
            prod_id = prod_sample[j]

            # Skip if customer churned before this date
            if cust_id in churn_dates and date > churn_dates[cust_id]:
                continue

            promo_prob = PROMO_SEASONS.get(date.month, 0.1)
            promo = rng.random() < promo_prob
            seasonal_mult = _seasonal_multiplier(date)

            qty = int(max(1, rng.poisson(lam=1.5 * seasonal_mult)))
            base_price = prices.get(prod_id, 29.99)
            discount = round(rng.uniform(0.05, 0.30), 2) if promo else round(rng.uniform(0.0, 0.05), 2)
            unit_price = round(base_price * (1 - discount), 2)
            total = round(unit_price * qty, 2)
            is_returned = rng.random() < 0.04  # 4% return rate

            records.append({
                "transaction_id": f"T{batch_start + j + 1:08d}",
                "customer_id": cust_id,
                "product_id": prod_id,
                "transaction_date": date,
                "quantity": qty,
                "unit_price": unit_price,
                "discount": discount,
                "total_amount": total,
                "promo_flag": promo,
                "channel": random.choice(CHANNELS),
                "is_returned": is_returned,
            })

    df = pd.DataFrame(records)
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df = df.sort_values("transaction_date").reset_index(drop=True)

    logger.info(f"Generated {len(df):,} transactions.")
    return df


def compute_daily_demand(
    transactions: pd.DataFrame,
    products: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate transactions to daily product-level demand.
    Used as input to demand forecasting models.
    """
    logger.info("Computing daily demand aggregates...")

    # Filter out returns
    tx = transactions[~transactions["is_returned"]].copy()

    daily = (
        tx.groupby(["product_id", pd.Grouper(key="transaction_date", freq="D")])
        .agg(
            daily_units=("quantity", "sum"),
            daily_revenue=("total_amount", "sum"),
            transaction_count=("transaction_id", "nunique"),
            promo_flag=("promo_flag", "max"),
        )
        .reset_index()
    )

    # Fill missing dates per product
    date_range = pd.date_range(
        transactions["transaction_date"].min(),
        transactions["transaction_date"].max(),
        freq="D",
    )
    product_ids = products["product_id"].values
    idx = pd.MultiIndex.from_product(
        [product_ids, date_range], names=["product_id", "transaction_date"]
    )
    daily = daily.set_index(["product_id", "transaction_date"]).reindex(idx, fill_value=0).reset_index()

    # Feature engineering
    daily = daily.sort_values(["product_id", "transaction_date"])
    daily["day_of_week"] = daily["transaction_date"].dt.dayofweek
    daily["month"] = daily["transaction_date"].dt.month
    daily["quarter"] = daily["transaction_date"].dt.quarter
    daily["year"] = daily["transaction_date"].dt.year

    # Lag features (per product)
    daily["lag_7d_sales"] = daily.groupby("product_id")["daily_units"].shift(7).fillna(0)
    daily["lag_30d_sales"] = daily.groupby("product_id")["daily_units"].shift(30).fillna(0)
    daily["rolling_mean_14d"] = (
        daily.groupby("product_id")["daily_units"]
        .transform(lambda x: x.shift(1).rolling(14, min_periods=1).mean())
        .fillna(0)
    )
    daily["rolling_std_7d"] = (
        daily.groupby("product_id")["daily_units"]
        .transform(lambda x: x.shift(1).rolling(7, min_periods=1).std())
        .fillna(0)
    )

    logger.info(f"Daily demand: {len(daily):,} rows for {daily['product_id'].nunique():,} products.")
    return daily


def compute_rfm_features(
    transactions: pd.DataFrame,
    reference_date: datetime = None,
) -> pd.DataFrame:
    """
    Compute RFM (Recency, Frequency, Monetary) features per customer.
    """
    logger.info("Computing RFM features...")

    if reference_date is None:
        reference_date = transactions["transaction_date"].max() + timedelta(days=1)

    tx = transactions[~transactions["is_returned"]].copy()

    rfm = (
        tx.groupby("customer_id")
        .agg(
            last_purchase=("transaction_date", "max"),
            purchase_frequency=("transaction_id", "nunique"),
            total_spend=("total_amount", "sum"),
            avg_order_value=("total_amount", "mean"),
            basket_size=("quantity", "mean"),
            order_count=("transaction_id", "nunique"),
        )
        .reset_index()
    )

    rfm["recency_days"] = (
        reference_date - rfm["last_purchase"]
    ).dt.days.astype(int)
    rfm["avg_order_value"] = rfm["avg_order_value"].round(2)
    rfm["total_spend"] = rfm["total_spend"].round(2)

    # Compute RFM scores (1–5)
    rfm["r_score"] = pd.qcut(rfm["recency_days"], q=5, labels=[5, 4, 3, 2, 1]).astype(int)
    rfm["f_score"] = pd.qcut(rfm["purchase_frequency"].clip(upper=rfm["purchase_frequency"].quantile(0.99)), q=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
    rfm["m_score"] = pd.qcut(rfm["total_spend"].clip(upper=rfm["total_spend"].quantile(0.99)), q=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
    rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

    logger.info(f"RFM features computed for {len(rfm):,} customers.")
    return rfm


def compute_churn_features(
    transactions: pd.DataFrame,
    customers: pd.DataFrame,
    reference_date: datetime = None,
) -> pd.DataFrame:
    """
    Compute churn prediction features per customer.
    """
    logger.info("Computing churn features...")

    if reference_date is None:
        reference_date = transactions["transaction_date"].max()

    tx = transactions.copy()
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"])

    # Split into two halves for trend computation
    mid_date = tx["transaction_date"].min() + (tx["transaction_date"].max() - tx["transaction_date"].min()) / 2

    def _agg_period(df: pd.DataFrame) -> pd.DataFrame:
        return (
            df.groupby("customer_id")
            .agg(
                order_count=("transaction_id", "nunique"),
                avg_basket=("quantity", "mean"),
                refund_count=("is_returned", "sum"),
                total_orders=("transaction_id", "nunique"),
            )
            .reset_index()
        )

    early = _agg_period(tx[tx["transaction_date"] <= mid_date])
    late = _agg_period(tx[tx["transaction_date"] > mid_date])

    last_order = (
        tx.groupby("customer_id")["transaction_date"]
        .max()
        .reset_index()
        .rename(columns={"transaction_date": "last_order_date"})
    )
    last_order["days_since_last_order"] = (
        reference_date - last_order["last_order_date"]
    ).dt.days

    churn_df = last_order.merge(
        early.rename(columns={"order_count": "order_count_early", "avg_basket": "basket_early", "total_orders": "total_orders_early", "refund_count": "refund_early"}),
        on="customer_id",
        how="left",
    ).merge(
        late.rename(columns={"order_count": "order_count_late", "avg_basket": "basket_late", "total_orders": "total_orders_late", "refund_count": "refund_late"}),
        on="customer_id",
        how="left",
    ).fillna(0)

    churn_df["order_freq_trend"] = (
        churn_df["order_count_late"] - churn_df["order_count_early"]
    )
    churn_df["basket_size_delta"] = (
        churn_df["basket_late"] - churn_df["basket_early"]
    )
    churn_df["refund_rate"] = (
        (churn_df["refund_early"] + churn_df["refund_late"])
        / (churn_df["total_orders_early"] + churn_df["total_orders_late"] + 1e-9)
    ).round(4)

    # Merge churn label from customers
    labels = customers[["customer_id", "is_churned"]].copy()
    churn_df = churn_df.merge(labels, on="customer_id", how="left")
    churn_df["is_churned"] = churn_df["is_churned"].fillna(False).astype(int)

    keep_cols = [
        "customer_id", "days_since_last_order", "order_count_early",
        "order_count_late", "order_freq_trend", "basket_early",
        "basket_late", "basket_size_delta", "refund_rate", "is_churned",
    ]
    churn_df = churn_df[keep_cols].copy()

    logger.info(f"Churn features: {len(churn_df):,} customers.")
    return churn_df


def save_data(
    products: pd.DataFrame,
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
    daily_demand: pd.DataFrame,
    rfm: pd.DataFrame,
    churn_features: pd.DataFrame,
    raw_path: str = "./data/raw",
    processed_path: str = "./data/processed",
) -> None:
    """Save all datasets to disk."""
    Path(raw_path).mkdir(parents=True, exist_ok=True)
    Path(processed_path).mkdir(parents=True, exist_ok=True)

    logger.info("Saving datasets to disk...")
    products.to_parquet(f"{raw_path}/products.parquet", index=False)
    customers.to_parquet(f"{raw_path}/customers.parquet", index=False)
    transactions.to_parquet(f"{raw_path}/transactions.parquet", index=False)
    daily_demand["promo_flag"] = daily_demand["promo_flag"].astype(int)
    daily_demand.to_parquet(f"{processed_path}/daily_demand.parquet", index=False)
    rfm.to_parquet(f"{processed_path}/rfm_features.parquet", index=False)
    churn_features.to_parquet(f"{processed_path}/churn_features.parquet", index=False)

    # Also save CSV summaries for quick inspection
    products.head(100).to_csv(f"{raw_path}/products_sample.csv", index=False)
    customers.head(100).to_csv(f"{raw_path}/customers_sample.csv", index=False)
    transactions.head(1000).to_csv(f"{raw_path}/transactions_sample.csv", index=False)

    logger.info("All data saved successfully.")


def load_data(
    raw_path: str = "./data/raw",
    processed_path: str = "./data/processed",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all preprocessed datasets from disk."""
    products = pd.read_parquet(f"{raw_path}/products.parquet")
    customers = pd.read_parquet(f"{raw_path}/customers.parquet")
    transactions = pd.read_parquet(f"{raw_path}/transactions.parquet")
    daily_demand = pd.read_parquet(f"{processed_path}/daily_demand.parquet")
    rfm = pd.read_parquet(f"{processed_path}/rfm_features.parquet")
    churn_features = pd.read_parquet(f"{processed_path}/churn_features.parquet")
    return products, customers, transactions, daily_demand, rfm, churn_features
