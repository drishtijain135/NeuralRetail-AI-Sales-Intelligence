"""
tests/unit/test_forecasting.py
────────────────────────────────
Unit tests for demand forecasting components.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.ml.forecasting.xgboost_model import XGBoostForecaster, FEATURE_COLS
from app.ml.forecasting.ensemble import EnsembleForecaster
from app.utils.helpers import mape, smape


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_demand_df(n_days: int = 200, promo_rate: float = 0.1, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic daily demand DataFrame for testing."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    units = np.clip(rng.poisson(lam=20, size=n_days), 0, None).astype(float)

    # Add seasonality
    units += 5 * np.sin(np.arange(n_days) * 2 * np.pi / 7)
    units = np.clip(units, 0, None)

    df = pd.DataFrame({
        "product_id": "P00001",
        "transaction_date": dates,
        "daily_units": units,
        "daily_revenue": units * 29.99,
        "promo_flag": rng.random(n_days) < promo_rate,
        "day_of_week": dates.dayofweek,
        "month": dates.month,
        "quarter": dates.quarter,
        "year": dates.year,
    })

    # Add lag features
    df["lag_7d_sales"] = df["daily_units"].shift(7).fillna(0)
    df["lag_30d_sales"] = df["daily_units"].shift(30).fillna(0)
    df["rolling_mean_14d"] = df["daily_units"].shift(1).rolling(14, min_periods=1).mean().fillna(0)
    df["rolling_std_7d"] = df["daily_units"].shift(1).rolling(7, min_periods=1).std().fillna(0)
    df["promo_flag"] = df["promo_flag"].astype(float)

    return df


# ── XGBoost Tests ─────────────────────────────────────────────────────────────

class TestXGBoostForecaster:

    def test_fit_returns_self(self):
        df = make_demand_df(200)
        model = XGBoostForecaster(n_estimators=50)
        result = model.fit(df)
        assert result is model
        assert model.is_fitted

    def test_fit_computes_metrics(self):
        df = make_demand_df(200)
        model = XGBoostForecaster(n_estimators=50)
        model.fit(df)
        assert "mae" in model.metrics_
        assert "rmse" in model.metrics_
        assert "mape" in model.metrics_
        assert model.metrics_["mae"] >= 0
        assert model.metrics_["rmse"] >= 0

    def test_predict_shape(self):
        df = make_demand_df(200)
        model = XGBoostForecaster(n_estimators=50)
        model.fit(df)
        X = df[FEATURE_COLS].fillna(0).head(10)
        preds = model.predict(X)
        assert len(preds) == 10
        assert all(p >= 0 for p in preds)

    def test_predict_without_fit_raises(self):
        model = XGBoostForecaster()
        with pytest.raises(RuntimeError):
            model.predict(pd.DataFrame())

    def test_feature_importance(self):
        df = make_demand_df(200)
        model = XGBoostForecaster(n_estimators=50)
        model.fit(df)
        fi = model.feature_importance()
        assert isinstance(fi, pd.DataFrame)
        assert "feature" in fi.columns
        assert "importance" in fi.columns
        assert len(fi) > 0

    def test_save_load_roundtrip(self, tmp_path):
        df = make_demand_df(200)
        model = XGBoostForecaster(n_estimators=50)
        model.fit(df)

        save_path = tmp_path / "xgb.pkl"
        model.save(save_path)

        loaded = XGBoostForecaster.load(save_path)
        assert loaded.is_fitted

        X = df[FEATURE_COLS].fillna(0).head(5)
        orig_preds = model.predict(X)
        load_preds = loaded.predict(X)
        np.testing.assert_array_almost_equal(orig_preds, load_preds)

    def test_cross_validate(self):
        df = make_demand_df(300)
        model = XGBoostForecaster(n_estimators=30)
        cv = model.cross_validate(df, n_splits=3)
        assert "cv_mae_mean" in cv
        assert "cv_rmse_mean" in cv
        assert cv["cv_mae_mean"] >= 0

    def test_predictions_non_negative(self):
        df = make_demand_df(200)
        model = XGBoostForecaster(n_estimators=50)
        model.fit(df)
        X = df[FEATURE_COLS].fillna(0)
        preds = model.predict(X)
        assert all(p >= 0 for p in preds)


# ── Ensemble Tests ────────────────────────────────────────────────────────────

class TestEnsembleForecaster:

    def test_fit_and_predict(self):
        df = make_demand_df(200)
        ensemble = EnsembleForecaster(alpha=0.4, horizon_days=14)
        ensemble.fit(df, product_id="TEST001", log_mlflow=False)

        assert ensemble.is_fitted
        assert ensemble.prophet.is_fitted
        assert ensemble.xgb.is_fitted

    def test_predict_output_shape(self):
        df = make_demand_df(200)
        ensemble = EnsembleForecaster(alpha=0.4, horizon_days=14)
        ensemble.fit(df, product_id="TEST001", log_mlflow=False)

        fc = ensemble.predict(horizon_days=14, last_known_df=df.tail(60))
        assert len(fc) == 14
        assert "ensemble_yhat" in fc.columns
        assert "prophet_yhat" in fc.columns
        assert "xgb_yhat" in fc.columns
        assert "yhat_lower" in fc.columns
        assert "yhat_upper" in fc.columns

    def test_predict_non_negative(self):
        df = make_demand_df(200)
        ensemble = EnsembleForecaster(alpha=0.4, horizon_days=14)
        ensemble.fit(df, product_id="TEST001", log_mlflow=False)
        fc = ensemble.predict(horizon_days=14, last_known_df=df.tail(60))
        assert (fc["ensemble_yhat"] >= 0).all()

    def test_alpha_blend(self):
        """Test that alpha=1.0 gives pure Prophet output."""
        df = make_demand_df(200)

        e_prophet = EnsembleForecaster(alpha=1.0, horizon_days=7)
        e_prophet.fit(df, product_id="T1", log_mlflow=False)
        fc_prophet = e_prophet.predict(horizon_days=7, last_known_df=df.tail(60))

        # prophet_yhat == ensemble_yhat when alpha=1
        pd.testing.assert_series_equal(
            fc_prophet["prophet_yhat"], fc_prophet["ensemble_yhat"], check_names=False
        )

    def test_insufficient_data_raises(self):
        df = make_demand_df(20)  # Too few rows
        ensemble = EnsembleForecaster()
        with pytest.raises(ValueError):
            ensemble.fit(df, product_id="TINY", log_mlflow=False)

    def test_save_load_roundtrip(self, tmp_path):
        df = make_demand_df(200)
        ensemble = EnsembleForecaster(alpha=0.4, horizon_days=7)
        ensemble.fit(df, product_id="SAVE_TEST", log_mlflow=False)

        path = tmp_path / "ensemble.pkl"
        ensemble.save(path)
        loaded = EnsembleForecaster.load(path)
        assert loaded.is_fitted
        assert loaded.alpha == 0.4


# ── Metric Tests ──────────────────────────────────────────────────────────────

class TestMetrics:

    def test_mape_perfect(self):
        y = np.array([10.0, 20.0, 30.0])
        assert mape(y, y) == pytest.approx(0.0, abs=1e-6)

    def test_mape_known_value(self):
        y_true = np.array([100.0])
        y_pred = np.array([110.0])
        assert mape(y_true, y_pred) == pytest.approx(10.0, rel=0.01)

    def test_smape_symmetry(self):
        y = np.array([10.0, 20.0])
        assert smape(y, y) == pytest.approx(0.0, abs=1e-6)

    def test_mape_zeros_handled(self):
        y_true = np.array([0.0, 10.0])
        y_pred = np.array([5.0, 10.0])
        # Should not raise despite zero in y_true
        result = mape(y_true, y_pred)
        assert result >= 0
