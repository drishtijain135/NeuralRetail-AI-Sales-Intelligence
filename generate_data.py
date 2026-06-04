"""
generate_data.py
─────────────────
Standalone script: generates all synthetic retail data and saves to disk.

Usage:
    python generate_data.py
    python generate_data.py --customers 10000 --products 500 --transactions 100000

Creates:
    data/raw/products.parquet
    data/raw/customers.parquet
    data/raw/transactions.parquet
    data/processed/daily_demand.parquet
    data/processed/rfm_features.parquet
    data/processed/churn_features.parquet
"""

import argparse
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from app.core.config import settings
from app.core.logging import logger
from app.utils.data_generator import (
    generate_customers,
    generate_products,
    generate_transactions,
    compute_daily_demand,
    compute_rfm_features,
    compute_churn_features,
    save_data,
)
from app.utils.helpers import Timer


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic NeuralRetail data")
    parser.add_argument("--customers", type=int, default=settings.NUM_CUSTOMERS)
    parser.add_argument("--products", type=int, default=settings.NUM_PRODUCTS)
    parser.add_argument("--transactions", type=int, default=settings.NUM_TRANSACTIONS)
    parser.add_argument("--start-date", default=settings.DATA_START_DATE)
    parser.add_argument("--end-date", default=settings.DATA_END_DATE)
    parser.add_argument("--raw-path", default="data/raw")
    parser.add_argument("--processed-path", default="data/processed")
    return parser.parse_args()


def main():
    args = parse_args()

    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║   NeuralRetail – Data Generation         ║")
    logger.info("╚══════════════════════════════════════════╝")
    logger.info(f"  Customers    : {args.customers:,}")
    logger.info(f"  Products     : {args.products:,}")
    logger.info(f"  Transactions : {args.transactions:,}")
    logger.info(f"  Date range   : {args.start_date} → {args.end_date}")

    with Timer("total") as total_timer:
        # 1. Products
        with Timer("products"):
            products = generate_products(n=args.products)
        logger.info(f"✓ Products: {len(products):,}")

        # 2. Customers
        with Timer("customers"):
            customers = generate_customers(n=args.customers)
        logger.info(f"✓ Customers: {len(customers):,}")

        # 3. Transactions
        with Timer("transactions"):
            transactions = generate_transactions(
                customers=customers,
                products=products,
                n=args.transactions,
                start_date=args.start_date,
                end_date=args.end_date,
            )
        logger.info(f"✓ Transactions: {len(transactions):,}")

        # 4. Daily Demand (feature engineering)
        with Timer("daily_demand"):
            daily_demand = compute_daily_demand(transactions, products)
        logger.info(f"✓ Daily demand: {len(daily_demand):,} rows")

        # 5. RFM Features
        with Timer("rfm"):
            rfm = compute_rfm_features(transactions)
        logger.info(f"✓ RFM features: {len(rfm):,} customers")

        # 6. Churn Features
        with Timer("churn"):
            churn_features = compute_churn_features(transactions, customers)
        logger.info(f"✓ Churn features: {len(churn_features):,} customers")

        # 7. Save all data
        with Timer("save"):
            save_data(
                products=products,
                customers=customers,
                transactions=transactions,
                daily_demand=daily_demand,
                rfm=rfm,
                churn_features=churn_features,
                raw_path=args.raw_path,
                processed_path=args.processed_path,
            )

    logger.info(f"✓ All data generated in {total_timer.elapsed:.1f}s")
    logger.info("Data saved to:")
    logger.info(f"  Raw       → {args.raw_path}/")
    logger.info(f"  Processed → {args.processed_path}/")

    # Print quick summary stats
    logger.info("")
    logger.info("── Dataset Summary ──────────────────────")
    logger.info(f"  Products    : {len(products):,} across {products['category'].nunique()} categories")
    logger.info(f"  Customers   : {len(customers):,} | churned={customers['is_churned'].sum():,}")
    logger.info(f"  Transactions: {len(transactions):,} | returned={transactions['is_returned'].sum():,}")
    logger.info(f"  Revenue     : ${transactions['total_amount'].sum():,.0f}")
    logger.info(f"  Date range  : {transactions['transaction_date'].min().date()} → {transactions['transaction_date'].max().date()}")


if __name__ == "__main__":
    main()
