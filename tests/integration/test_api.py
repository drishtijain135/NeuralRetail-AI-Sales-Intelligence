"""
tests/integration/test_api.py
───────────────────────────────
Integration tests for all FastAPI endpoints.
Uses TestClient (synchronous) – no live DB or Redis required.

Run with:
    pytest tests/integration/test_api.py -v
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from main import app

client = TestClient(app, raise_server_exceptions=False)


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_daily_demand(product_id: str = "P00001", n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    df = pd.DataFrame({
        "product_id": product_id,
        "transaction_date": dates,
        "daily_units": rng.integers(5, 50, size=n).astype(float),
        "daily_revenue": rng.uniform(100, 2000, size=n),
        "promo_flag": rng.random(n) < 0.1,
        "day_of_week": dates.dayofweek,
        "month": dates.month,
        "quarter": dates.quarter,
        "lag_7d_sales": rng.integers(0, 50, n).astype(float),
        "lag_30d_sales": rng.integers(0, 50, n).astype(float),
        "rolling_mean_14d": rng.uniform(10, 40, n),
        "rolling_std_7d": rng.uniform(1, 10, n),
    })
    return df


def make_rfm_df(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "recency_days": rng.integers(1, 365, n),
        "purchase_frequency": rng.integers(1, 50, n),
        "avg_order_value": rng.uniform(10, 500, n).round(2),
        "total_spend": rng.uniform(100, 10000, n).round(2),
        "last_purchase": pd.Timestamp("2024-06-01"),
        "r_score": rng.integers(1, 6, n),
        "f_score": rng.integers(1, 6, n),
        "m_score": rng.integers(1, 6, n),
        "rfm_score": rng.integers(3, 16, n),
        "basket_size": rng.uniform(1, 5, n),
        "order_count": rng.integers(1, 50, n),
    })
    return df


def make_churn_df(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "days_since_last_order": rng.integers(1, 400, n),
        "order_count_early": rng.integers(1, 20, n),
        "order_count_late": rng.integers(0, 20, n),
        "order_freq_trend": rng.integers(-10, 10, n),
        "basket_early": rng.uniform(1, 5, n),
        "basket_late": rng.uniform(1, 5, n),
        "basket_size_delta": rng.uniform(-2, 2, n),
        "refund_rate": rng.uniform(0, 0.3, n),
        "is_churned": rng.integers(0, 2, n),
    })


# ── Health Endpoint ───────────────────────────────────────────────────────────

class TestHealth:

    def test_health_returns_200_or_503(self):
        response = client.get("/health")
        assert response.status_code in [200, 503]

    def test_health_has_status_key(self):
        response = client.get("/health")
        body = response.json()
        assert "status" in body
        assert body["status"] in ["healthy", "degraded"]

    def test_health_has_version(self):
        response = client.get("/health")
        body = response.json()
        assert "version" in body

    def test_root_endpoint(self):
        response = client.get("/")
        assert response.status_code == 200
        body = response.json()
        assert "app" in body
        assert "docs" in body


# ── Demand Endpoints ──────────────────────────────────────────────────────────

class TestDemandEndpoints:

    @patch("app.api.routers.demand.get_forecaster", return_value=None)
    @patch("app.api.routers.demand._load_daily_demand", return_value=make_daily_demand())
    def test_forecast_404_no_model(self, mock_demand, mock_forecaster):
        response = client.post("/api/v1/demand/forecast", json={"product_id": "P99999", "horizon_days": 7})
        assert response.status_code == 404

    @patch("app.api.routers.demand._load_daily_demand", return_value=make_daily_demand("P00001"))
    def test_history_200(self, mock_demand):
        response = client.get("/api/v1/demand/history/P00001?days=30")
        assert response.status_code == 200
        body = response.json()
        assert "history" in body
        assert "product_id" in body
        assert body["product_id"] == "P00001"

    @patch("app.api.routers.demand._load_daily_demand", return_value=make_daily_demand("P00001"))
    def test_history_returns_correct_fields(self, mock_demand):
        response = client.get("/api/v1/demand/history/P00001?days=14")
        body = response.json()
        if body.get("history"):
            point = body["history"][0]
            assert "date" in point
            assert "daily_units" in point
            assert "promo_flag" in point

    @patch("app.api.routers.demand._load_daily_demand", return_value=pd.DataFrame())
    def test_history_503_no_data(self, mock_demand):
        response = client.get("/api/v1/demand/history/P00001")
        assert response.status_code in [503, 404]


# ── Customer Endpoints ────────────────────────────────────────────────────────

class TestCustomerEndpoints:

    @patch("app.api.routers.customers._load_rfm", return_value=make_rfm_df())
    @patch("app.api.routers.customers._load_kmeans", return_value=None)
    def test_segment_post_200(self, mock_km, mock_rfm):
        response = client.post("/api/v1/customers/segment", json={"n_clusters": 5, "use_rfm": True})
        assert response.status_code == 200
        body = response.json()
        assert "segments" in body
        assert "total_customers" in body
        assert body["total_customers"] == 100

    @patch("app.api.routers.customers._load_rfm", return_value=pd.DataFrame())
    @patch("app.api.routers.customers._load_kmeans", return_value=None)
    def test_segment_503_no_data(self, mock_km, mock_rfm):
        response = client.post("/api/v1/customers/segment", json={})
        assert response.status_code == 503

    @patch("app.api.routers.customers._load_rfm", return_value=make_rfm_df())
    @patch("app.api.routers.customers._load_kmeans", return_value=None)
    def test_segment_with_include_customers(self, mock_km, mock_rfm):
        response = client.post(
            "/api/v1/customers/segment?include_customers=true",
            json={"use_rfm": True},
        )
        assert response.status_code == 200
        body = response.json()
        assert body.get("customers") is not None

    @patch("app.api.routers.customers._load_customers", return_value=pd.DataFrame())
    @patch("app.api.routers.customers._load_rfm", return_value=pd.DataFrame())
    def test_profile_503_no_data(self, mock_rfm, mock_cust):
        response = client.get("/api/v1/customers/C00001/profile")
        assert response.status_code in [503, 404]


# ── Churn Endpoints ───────────────────────────────────────────────────────────

class TestChurnEndpoints:

    @patch("app.api.routers.churn.get_churn_model", return_value=None)
    @patch("app.api.routers.churn._load_churn_features", return_value=make_churn_df())
    def test_predict_503_no_model(self, mock_feat, mock_model):
        response = client.post("/api/v1/churn/predict", json={"threshold": 0.5})
        assert response.status_code == 503

    @patch("app.api.routers.churn.get_churn_model", return_value=None)
    @patch("app.api.routers.churn._load_churn_features", return_value=make_churn_df())
    def test_at_risk_503_no_model(self, mock_feat, mock_model):
        response = client.get("/api/v1/churn/at-risk")
        assert response.status_code == 503

    def test_predict_validates_threshold(self):
        response = client.post("/api/v1/churn/predict", json={"threshold": 1.5})
        assert response.status_code == 422  # Validation error

    def test_predict_validates_threshold_negative(self):
        response = client.post("/api/v1/churn/predict", json={"threshold": -0.1})
        assert response.status_code == 422


# ── Inventory Endpoints ───────────────────────────────────────────────────────

class TestInventoryEndpoints:

    def make_products(self, n=20):
        rng = np.random.default_rng(42)
        return pd.DataFrame({
            "product_id": [f"P{i:04d}" for i in range(n)],
            "name": [f"Product {i}" for i in range(n)],
            "category": rng.choice(["Electronics", "Clothing"], n),
            "unit_price": rng.uniform(10, 200, n).round(2),
            "cost_price": rng.uniform(5, 100, n).round(2),
            "current_stock": rng.integers(0, 200, n),
            "lead_time_days": rng.integers(3, 14, n),
            "ordering_cost": 50.0,
            "holding_cost_pct": 0.25,
        })

    def make_demand(self, products):
        rng = np.random.default_rng(42)
        rows = []
        for pid in products["product_id"]:
            for d in pd.date_range("2024-01-01", periods=90, freq="D"):
                rows.append({"product_id": pid, "transaction_date": d, "daily_units": rng.integers(0, 20)})
        return pd.DataFrame(rows)

    @patch("app.api.routers.inventory._load_products")
    @patch("app.api.routers.inventory._load_daily_demand")
    def test_reorder_check_200(self, mock_demand, mock_products):
        prods = self.make_products()
        mock_products.return_value = prods
        mock_demand.return_value = self.make_demand(prods)
        response = client.post("/api/v1/inventory/reorder-check", json={"service_level": 0.95})
        assert response.status_code == 200
        body = response.json()
        assert "needs_reorder" in body
        assert "reorder_items" in body

    @patch("app.api.routers.inventory._load_products", return_value=pd.DataFrame())
    @patch("app.api.routers.inventory._load_daily_demand", return_value=pd.DataFrame())
    def test_reorder_check_503_no_data(self, mock_demand, mock_products):
        response = client.post("/api/v1/inventory/reorder-check", json={})
        assert response.status_code == 503

    @patch("app.api.routers.inventory._load_products")
    @patch("app.api.routers.inventory._load_daily_demand")
    def test_status_200(self, mock_demand, mock_products):
        prods = self.make_products()
        mock_products.return_value = prods
        mock_demand.return_value = self.make_demand(prods)
        response = client.get("/api/v1/inventory/status")
        assert response.status_code == 200
        body = response.json()
        assert "total_products" in body


# ── Revenue Endpoints ─────────────────────────────────────────────────────────

class TestRevenueEndpoints:

    def make_transactions(self, n=500):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", periods=n, freq="H")
        return pd.DataFrame({
            "transaction_id": [f"T{i:06d}" for i in range(n)],
            "customer_id": [f"C{rng.integers(0,100):05d}" for _ in range(n)],
            "product_id": [f"P{rng.integers(0,50):04d}" for _ in range(n)],
            "transaction_date": dates[:n],
            "quantity": rng.integers(1, 5, n),
            "total_amount": rng.uniform(10, 500, n).round(2),
            "promo_flag": rng.random(n) < 0.2,
            "channel": rng.choice(["online", "store"], n),
            "is_returned": rng.random(n) < 0.04,
        })

    @patch("app.api.routers.revenue._load_transactions")
    @patch("app.api.routers.revenue._load_products", return_value=None)
    def test_revenue_summary_200(self, mock_prod, mock_tx):
        mock_tx.return_value = self.make_transactions()
        response = client.get("/api/v1/revenue/summary?period=all_time")
        assert response.status_code == 200
        body = response.json()
        assert "total_revenue" in body
        assert "total_orders" in body
        assert "avg_order_value" in body
        assert "revenue_by_month" in body

    @patch("app.api.routers.revenue._load_transactions", return_value=pd.DataFrame())
    @patch("app.api.routers.revenue._load_products", return_value=None)
    def test_revenue_summary_503_no_data(self, mock_prod, mock_tx):
        response = client.get("/api/v1/revenue/summary")
        assert response.status_code == 503

    @patch("app.api.routers.revenue._load_transactions")
    @patch("app.api.routers.revenue._load_products", return_value=None)
    def test_revenue_summary_growth_fields(self, mock_prod, mock_tx):
        mock_tx.return_value = self.make_transactions(1000)
        response = client.get("/api/v1/revenue/summary?period=all_time&compare_previous=true")
        assert response.status_code == 200
