"""
tests/unit/test_segmentation.py
tests/unit/test_churn.py
tests/unit/test_inventory.py
──────────────────────────────
Unit tests for ML models: segmentation, churn, inventory.
All in one file for compactness.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.ml.segmentation.rfm import (
    assign_rfm_segment, run_rfm_analysis, rfm_segment_summary,
)
from app.ml.segmentation.kmeans import CustomerKMeans
from app.ml.churn.lgbm_classifier import ChurnClassifier
from app.ml.inventory.optimizer import (
    InventoryOptimizer,
    compute_eoq,
    compute_safety_stock,
    compute_reorder_point,
    compute_days_of_supply,
)


# ═════════════════════════════════════════════════════════════════════════════
# SEGMENTATION TESTS
# ═════════════════════════════════════════════════════════════════════════════

def make_rfm_df(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "recency_days": rng.integers(1, 365, size=n),
        "purchase_frequency": rng.integers(1, 50, size=n),
        "avg_order_value": rng.uniform(10, 500, size=n).round(2),
        "total_spend": rng.uniform(100, 10000, size=n).round(2),
        "last_purchase": pd.Timestamp("2024-01-01"),
        "basket_size": rng.uniform(1, 5, size=n).round(2),
        "order_count": rng.integers(1, 50, size=n),
    })

    # RFM scores (simulate)
    df["r_score"] = pd.qcut(df["recency_days"], q=5, labels=[5, 4, 3, 2, 1]).astype(int)
    df["f_score"] = pd.qcut(df["purchase_frequency"].clip(upper=40), q=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
    df["m_score"] = pd.qcut(df["total_spend"].clip(upper=8000), q=5, labels=[1, 2, 3, 4, 5], duplicates="drop").astype(int)
    df["rfm_score"] = df["r_score"] + df["f_score"] + df["m_score"]
    return df


class TestRFMAnalysis:

    def test_assign_rfm_segment_champions(self):
        row = pd.Series({"r_score": 5, "f_score": 5, "m_score": 5})
        seg = assign_rfm_segment(row)
        assert seg == "Champions"

    def test_assign_rfm_segment_lost(self):
        row = pd.Series({"r_score": 1, "f_score": 1, "m_score": 1})
        seg = assign_rfm_segment(row)
        assert seg in ["Lost", "Hibernating"]

    def test_run_rfm_analysis_adds_segment_column(self):
        df = make_rfm_df(200)
        result = run_rfm_analysis(df)
        assert "rfm_segment" in result.columns
        assert "segment_color" in result.columns
        assert result["rfm_segment"].notna().all()

    def test_rfm_segment_summary_shape(self):
        df = make_rfm_df(500)
        labeled = run_rfm_analysis(df)
        summary = rfm_segment_summary(labeled)
        assert isinstance(summary, pd.DataFrame)
        assert "rfm_segment" in summary.columns
        assert "customer_count" in summary.columns
        assert "total_revenue" in summary.columns
        assert summary["revenue_share_pct"].sum() == pytest.approx(100.0, rel=0.01)

    def test_all_customers_get_segment(self):
        df = make_rfm_df(300)
        result = run_rfm_analysis(df)
        assert (result["rfm_segment"] == "").sum() == 0
        assert result["rfm_segment"].isna().sum() == 0


class TestKMeans:

    def test_fit_assigns_labels(self):
        df = make_rfm_df(500)
        df = run_rfm_analysis(df)
        model = CustomerKMeans(n_clusters=3)
        model.fit(df, log_mlflow=False)
        assert model.is_fitted
        assert model.cluster_centers_ is not None
        assert len(model.cluster_centers_) == 3

    def test_metrics_present(self):
        df = make_rfm_df(500)
        df = run_rfm_analysis(df)
        model = CustomerKMeans(n_clusters=3)
        model.fit(df, log_mlflow=False)
        assert "silhouette_score" in model.metrics_
        assert "inertia" in model.metrics_
        assert 0 < model.metrics_["silhouette_score"] < 1

    def test_transform_adds_columns(self):
        df = make_rfm_df(500)
        df = run_rfm_analysis(df)
        model = CustomerKMeans(n_clusters=4)
        model.fit(df, log_mlflow=False)
        result = model.transform(df)
        assert "cluster" in result.columns
        assert "cluster_name" in result.columns

    def test_predict_valid_cluster_ids(self):
        df = make_rfm_df(500)
        df = run_rfm_analysis(df)
        model = CustomerKMeans(n_clusters=3)
        model.fit(df, log_mlflow=False)
        labels = model.predict(df)
        assert set(labels).issubset({0, 1, 2})

    def test_save_load(self, tmp_path):
        df = make_rfm_df(300)
        df = run_rfm_analysis(df)
        model = CustomerKMeans(n_clusters=3)
        model.fit(df, log_mlflow=False)
        path = tmp_path / "kmeans.pkl"
        model.save(path)
        loaded = CustomerKMeans.load(path)
        assert loaded.is_fitted
        np.testing.assert_array_equal(model.predict(df), loaded.predict(df))


# ═════════════════════════════════════════════════════════════════════════════
# CHURN TESTS
# ═════════════════════════════════════════════════════════════════════════════

def make_churn_df(n: int = 2000, churn_rate: float = 0.2, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    is_churned = (rng.random(n) < churn_rate).astype(int)
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "days_since_last_order": np.where(is_churned, rng.integers(180, 400, n), rng.integers(1, 90, n)),
        "order_count_early": rng.integers(1, 20, n),
        "order_count_late": np.where(is_churned, rng.integers(0, 3, n), rng.integers(3, 20, n)),
        "order_freq_trend": np.where(is_churned, rng.integers(-10, 0, n), rng.integers(0, 10, n)),
        "basket_early": rng.uniform(1, 5, n),
        "basket_late": rng.uniform(1, 5, n),
        "basket_size_delta": rng.uniform(-2, 2, n),
        "refund_rate": rng.uniform(0, 0.3, n),
        "is_churned": is_churned,
    })


class TestChurnClassifier:

    def test_fit_basic(self):
        df = make_churn_df(2000)
        model = ChurnClassifier(n_estimators=50)
        model.fit(df, test_size=0.2, log_mlflow=False)
        assert model.is_fitted
        assert "roc_auc" in model.metrics_
        assert model.metrics_["roc_auc"] > 0.5  # Better than random

    def test_predict_proba_range(self):
        df = make_churn_df(2000)
        model = ChurnClassifier(n_estimators=50)
        model.fit(df, log_mlflow=False)
        probas = model.predict_proba(df)
        assert probas.min() >= 0.0
        assert probas.max() <= 1.0
        assert len(probas) == len(df)

    def test_predict_binary(self):
        df = make_churn_df(2000)
        model = ChurnClassifier(n_estimators=50, threshold=0.5)
        model.fit(df, log_mlflow=False)
        preds = model.predict(df)
        assert set(preds).issubset({0, 1})

    def test_predict_with_score_columns(self):
        df = make_churn_df(2000)
        model = ChurnClassifier(n_estimators=50)
        model.fit(df, log_mlflow=False)
        scored = model.predict_with_score(df)
        assert "churn_probability" in scored.columns
        assert "is_at_risk" in scored.columns
        assert "risk_tier" in scored.columns

    def test_risk_tiers_valid(self):
        df = make_churn_df(2000)
        model = ChurnClassifier(n_estimators=50)
        model.fit(df, log_mlflow=False)
        scored = model.predict_with_score(df)
        assert scored["risk_tier"].isin(["Low", "Medium", "High"]).all()

    def test_threshold_affects_predictions(self):
        df = make_churn_df(2000)
        model_low = ChurnClassifier(n_estimators=50, threshold=0.2)
        model_high = ChurnClassifier(n_estimators=50, threshold=0.8)
        model_low.fit(df, log_mlflow=False)
        model_high.fit(df, log_mlflow=False)
        preds_low = model_low.predict(df)
        preds_high = model_high.predict(df)
        # Low threshold → more positives
        assert preds_low.sum() >= preds_high.sum()

    def test_feature_importance(self):
        df = make_churn_df(2000)
        model = ChurnClassifier(n_estimators=50)
        model.fit(df, log_mlflow=False)
        fi = model.feature_importance()
        assert len(fi) > 0
        assert "feature" in fi.columns
        assert "importance" in fi.columns

    def test_save_load(self, tmp_path):
        df = make_churn_df(1000)
        model = ChurnClassifier(n_estimators=30)
        model.fit(df, log_mlflow=False)
        path = tmp_path / "churn.pkl"
        model.save(path)
        loaded = ChurnClassifier.load(path)
        assert loaded.is_fitted
        np.testing.assert_array_almost_equal(
            model.predict_proba(df), loaded.predict_proba(df)
        )


# ═════════════════════════════════════════════════════════════════════════════
# INVENTORY TESTS
# ═════════════════════════════════════════════════════════════════════════════

class TestInventoryFormulas:

    def test_eoq_basic(self):
        eoq = compute_eoq(annual_demand=1000, ordering_cost=50, unit_price=25, holding_cost_pct=0.25)
        assert eoq > 0
        # Wilson formula: sqrt(2*1000*50 / (25*0.25)) = sqrt(16000) ≈ 126.5
        assert eoq == pytest.approx(126.49, rel=0.01)

    def test_eoq_zero_demand_returns_zero(self):
        assert compute_eoq(0, 50, 25) == 0.0

    def test_safety_stock_positive(self):
        ss = compute_safety_stock(avg_daily_demand=10, std_daily_demand=3, lead_time_days=7)
        assert ss > 0

    def test_safety_stock_higher_service_level(self):
        ss_95 = compute_safety_stock(10, 3, 7, service_level=0.95)
        ss_99 = compute_safety_stock(10, 3, 7, service_level=0.99)
        assert ss_99 > ss_95

    def test_reorder_point_formula(self):
        rop = compute_reorder_point(avg_daily_demand=10, lead_time_days=7, safety_stock=30)
        assert rop == pytest.approx(100.0, rel=0.01)  # 10*7 + 30

    def test_days_of_supply(self):
        dos = compute_days_of_supply(current_stock=100, avg_daily_demand=10)
        assert dos == pytest.approx(10.0)

    def test_days_of_supply_zero_demand(self):
        dos = compute_days_of_supply(100, 0)
        assert dos == float("inf")


class TestInventoryOptimizer:

    def _make_products_df(self, n: int = 50) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        return pd.DataFrame({
            "product_id": [f"P{i:04d}" for i in range(n)],
            "name": [f"Product {i}" for i in range(n)],
            "category": rng.choice(["Electronics", "Clothing", "Food"], size=n),
            "unit_price": rng.uniform(10, 200, n).round(2),
            "cost_price": rng.uniform(5, 100, n).round(2),
            "current_stock": rng.integers(0, 200, n),
            "lead_time_days": rng.integers(3, 14, n),
            "ordering_cost": rng.uniform(20, 100, n).round(2),
            "holding_cost_pct": rng.uniform(0.15, 0.30, n).round(3),
        })

    def _make_demand_df(self, products: pd.DataFrame, n_days: int = 90) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        rows = []
        dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
        for pid in products["product_id"]:
            for d in dates:
                rows.append({"product_id": pid, "transaction_date": d, "daily_units": rng.integers(0, 20)})
        return pd.DataFrame(rows)

    def test_optimize_catalog_runs(self):
        products = self._make_products_df(20)
        demand = self._make_demand_df(products)
        opt = InventoryOptimizer()
        result = opt.optimize_catalog(products, demand)
        assert "eoq_optimized" in result.columns
        assert "safety_stock_optimized" in result.columns
        assert "reorder_point_optimized" in result.columns
        assert "needs_reorder" in result.columns
        assert "stockout_risk" in result.columns

    def test_stockout_risk_valid_values(self):
        products = self._make_products_df(20)
        demand = self._make_demand_df(products)
        opt = InventoryOptimizer()
        result = opt.optimize_catalog(products, demand)
        assert result["stockout_risk"].isin(["OK", "Warning", "Critical"]).all()

    def test_inventory_summary_keys(self):
        products = self._make_products_df(20)
        demand = self._make_demand_df(products)
        opt = InventoryOptimizer()
        result = opt.optimize_catalog(products, demand)
        summary = opt.inventory_summary(result)
        expected_keys = [
            "total_products", "needs_reorder", "critical_stockout",
            "warning", "ok", "total_inventory_value", "avg_days_of_supply",
        ]
        for k in expected_keys:
            assert k in summary

    def test_reorder_recommendations_returns_df(self):
        products = self._make_products_df(30)
        demand = self._make_demand_df(products)
        opt = InventoryOptimizer()
        result = opt.optimize_catalog(products, demand)
        recs = opt.reorder_recommendations(result)
        assert isinstance(recs, pd.DataFrame)
        if len(recs) > 0:
            assert "product_id" in recs.columns
