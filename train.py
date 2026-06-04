"""
train.py
─────────
NeuralRetail ML training pipeline.

Trains and persists:
  1. Ensemble Forecasters  (Prophet + XGBoost per product – top N by volume)
  2. KMeans Customer Segmentation
  3. LightGBM Churn Classifier

All runs are tracked in MLflow.

Usage:
    python train.py
    python train.py --forecast-products 50 --skip-forecast
"""

import argparse
import sys
from pathlib import Path

import mlflow
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from app.core.config import settings
from app.core.logging import logger
from app.ml.forecasting.ensemble import EnsembleForecaster
from app.ml.segmentation.rfm import run_rfm_analysis
from app.ml.segmentation.kmeans import CustomerKMeans
from app.ml.churn.lgbm_classifier import ChurnClassifier
from app.utils.helpers import Timer


def parse_args():
    p = argparse.ArgumentParser(description="Train NeuralRetail ML models")
    p.add_argument("--forecast-products", type=int, default=50,
                   help="Number of top products to train forecasters for")
    p.add_argument("--skip-forecast", action="store_true")
    p.add_argument("--skip-segmentation", action="store_true")
    p.add_argument("--skip-churn", action="store_true")
    p.add_argument("--n-clusters", type=int, default=5)
    p.add_argument("--processed-path", default="data/processed")
    p.add_argument("--raw-path", default="data/raw")
    p.add_argument("--model-path", default=str(settings.model_path))
    return p.parse_args()


def load_data(args):
    """Load all processed datasets."""
    logger.info("Loading datasets...")
    daily = pd.read_parquet(f"{args.processed_path}/daily_demand.parquet")
    rfm = pd.read_parquet(f"{args.processed_path}/rfm_features.parquet")
    churn = pd.read_parquet(f"{args.processed_path}/churn_features.parquet")
    products = pd.read_parquet(f"{args.raw_path}/products.parquet")
    daily["transaction_date"] = pd.to_datetime(daily["transaction_date"])
    logger.info(
        f"Loaded | daily={len(daily):,} | rfm={len(rfm):,} | churn={len(churn):,}"
    )
    return daily, rfm, churn, products


def train_forecasters(daily: pd.DataFrame, products: pd.DataFrame, args) -> dict:
    """Train ensemble forecasters for top-N products by total sales."""
    logger.info(f"Training forecast models for top {args.forecast_products} products...")

    model_dir = Path(args.model_path)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Select top products by total units
    top_products = (
        daily.groupby("product_id")["daily_units"]
        .sum()
        .sort_values(ascending=False)
        .head(args.forecast_products)
        .index.tolist()
    )

    trained = {}
    failed = []

    for i, pid in enumerate(top_products):
        product_df = daily[daily["product_id"] == pid].copy()

        if len(product_df) < 60:
            logger.warning(f"Skipping {pid}: insufficient data ({len(product_df)} rows)")
            failed.append(pid)
            continue

        try:
            forecaster = EnsembleForecaster(
                alpha=0.4,
                horizon_days=settings.FORECAST_HORIZON_DAYS,
            )
            forecaster.fit(product_df, product_id=pid, log_mlflow=False)
            save_path = model_dir / f"forecast_{pid}.pkl"
            forecaster.save(save_path)
            trained[pid] = forecaster

            if (i + 1) % 10 == 0:
                logger.info(f"  Forecast progress: {i+1}/{len(top_products)}")

        except Exception as exc:
            logger.error(f"Forecast training failed for {pid}: {exc}")
            failed.append(pid)

    logger.info(
        f"Forecast training done | trained={len(trained)} | failed={len(failed)}"
    )
    return trained


def train_segmentation(rfm: pd.DataFrame, args) -> CustomerKMeans:
    """Train KMeans customer segmentation model."""
    logger.info("Training KMeans customer segmentation...")

    # Apply RFM labels
    rfm_labeled = run_rfm_analysis(rfm)

    model = CustomerKMeans(n_clusters=args.n_clusters)
    model.fit(rfm_labeled, log_mlflow=False)

    save_path = Path(args.model_path) / "kmeans_segmentation.pkl"
    model.save(save_path)
    logger.info(f"KMeans saved → {save_path}")

    # Log cluster profiles
    profile = model.cluster_profile(rfm_labeled)
    logger.info(f"Cluster profiles:\n{profile.to_string()}")

    return model


def train_churn(churn: pd.DataFrame, args) -> ChurnClassifier:
    """Train LightGBM churn classifier."""
    logger.info("Training LightGBM churn classifier...")

    # Shuffle before training
    churn = churn.sample(frac=1, random_state=settings.RANDOM_SEED).reset_index(drop=True)

    model = ChurnClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=63,
        class_weight="balanced",
        threshold=settings.CHURN_THRESHOLD,
    )
    model.fit(churn, test_size=0.2, log_mlflow=False)

    # Cross-validation
    cv = model.cross_validate(churn, n_splits=5)
    logger.info(f"Churn CV results: {cv}")

    save_path = Path(args.model_path) / "churn_lgbm.pkl"
    model.save(save_path)
    logger.info(f"Churn model saved → {save_path}")

    return model


def main():
    args = parse_args()

    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║   NeuralRetail – ML Training Pipeline    ║")
    logger.info("╚══════════════════════════════════════════╝")

    # Setup MLflow
    try:
        # mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        # mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
        logger.info(f"MLflow tracking: {settings.MLFLOW_TRACKING_URI}")
    except Exception as exc:
        logger.warning(f"MLflow setup failed (will skip logging): {exc}")

    # Load data
    try:
        daily, rfm, churn, products = load_data(args)
    except FileNotFoundError as exc:
        logger.error(f"Data files not found: {exc}")
        logger.error("Run 'python generate_data.py' first.")
        sys.exit(1)

    Path(args.model_path).mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name="neuralretail_training") as run:
    #   mlflow.log_params({
    #      "forecast_products": args.forecast_products,
     #       "n_clusters": args.n_clusters,
      #      "churn_threshold": settings.CHURN_THRESHOLD,
       # })

        results = {}

        # ── 1. Demand Forecasting ──────────────────────────────────────────
        if not args.skip_forecast:
            with Timer("forecast_training") as t:
                trained_forecasters = train_forecasters(daily, products, args)
            results["forecast_models"] = len(trained_forecasters)
           # mlflow.log_metric("forecast_models_trained", len(trained_forecasters))
            logger.info(f"✓ Forecast training: {t.elapsed:.1f}s | {len(trained_forecasters)} models")

        # ── 2. Customer Segmentation ───────────────────────────────────────
        if not args.skip_segmentation:
            with Timer("segmentation_training") as t:
                kmeans = train_segmentation(rfm, args)
           # mlflow.log_metrics(kmeans.metrics_)
            logger.info(f"✓ Segmentation training: {t.elapsed:.1f}s")

        # ── 3. Churn Prediction ────────────────────────────────────────────
        if not args.skip_churn:
            with Timer("churn_training") as t:
                churn_model = train_churn(churn, args)
            # mlflow.log_metrics(churn_model.metrics_)
            logger.info(f"✓ Churn training: {t.elapsed:.1f}s")

        # ── Summary ────────────────────────────────────────────────────────
        logger.info("")
        logger.info("── Training Summary ─────────────────────")
        if not args.skip_forecast:
            logger.info(f"  Forecast models  : {len(trained_forecasters)}")
        if not args.skip_segmentation:
            logger.info(f"  KMeans clusters  : {kmeans.n_clusters}")
            logger.info(f"  Silhouette score : {kmeans.metrics_['silhouette_score']:.4f}")
        if not args.skip_churn:
            logger.info(f"  Churn AUC        : {churn_model.metrics_['roc_auc']:.4f}")
            logger.info(f"  Churn F1         : {churn_model.metrics_['f1']:.4f}")
        logger.info(f"  Models saved to  : {args.model_path}/")
        # logger.info(f"  MLflow run ID    : {run.info.run_id}")


if __name__ == "__main__":
    main()
