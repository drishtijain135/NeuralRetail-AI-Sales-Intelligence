"""
app/ml/forecasting/ensemble.py
────────────────────────────────
Prophet + XGBoost Ensemble Forecaster.

Strategy:
  1. Prophet captures trend + seasonality (long-range patterns)
  2. XGBoost captures residuals + short-range lag signals
  3. Final forecast = weighted blend of both outputs
"""

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from app.core.config import settings
from app.core.logging import logger
from app.ml.forecasting.prophet_model import ProphetForecaster
from app.ml.forecasting.xgboost_model import XGBoostForecaster, FEATURE_COLS
from app.utils.helpers import mape, smape, Timer


class EnsembleForecaster:
    """
    Blended Prophet + XGBoost demand forecaster.

    The blend weight `alpha` controls Prophet's contribution:
      forecast = alpha * prophet_pred + (1 - alpha) * xgb_pred
    """

    def __init__(self, alpha: float = 0.4, horizon_days: int = 30):
        """
        Parameters
        ----------
        alpha : float
            Weight for Prophet predictions (0 = pure XGBoost, 1 = pure Prophet)
        horizon_days : int
            Default forecast horizon
        """
        self.alpha = alpha
        self.horizon_days = horizon_days
        self.prophet = ProphetForecaster()
        self.xgb = XGBoostForecaster()
        self.is_fitted: bool = False
        self.metrics_: Dict = {}
        self.product_id: Optional[str] = None

    def fit(
        self,
        df: pd.DataFrame,
        product_id: str = "unknown",
        log_mlflow: bool = True,
    ) -> "EnsembleForecaster":
        """
        Fit both component models on product-level daily demand data.

        Parameters
        ----------
        df : DataFrame with [transaction_date, daily_units, promo_flag, + features]
        product_id : product identifier for logging
        log_mlflow : whether to log params/metrics to MLflow
        """
        self.product_id = product_id
        df = df.sort_values("transaction_date").reset_index(drop=True)

        if len(df) < 60:
            raise ValueError(
                f"Insufficient data for {product_id}: need ≥60 rows, got {len(df)}."
            )

        with Timer("ensemble_fit") as t:
            # ── Prophet ──────────────────────────────────────────────────────
            logger.info(f"Fitting Prophet for {product_id}...")
            self.prophet.fit(df)

            # ── XGBoost ──────────────────────────────────────────────────────
            logger.info(f"Fitting XGBoost for {product_id}...")
            self.xgb.fit(df)

        self.is_fitted = True
        self.metrics_ = {
            **{f"xgb_{k}": v for k, v in self.xgb.metrics_.items()},
            "fit_time_s": round(t.elapsed, 3),
            "n_training_rows": len(df),
            "alpha": self.alpha,
        }

        if log_mlflow:
            self._log_to_mlflow(product_id)

        logger.info(
            f"Ensemble fitted for {product_id} in {t.elapsed:.2f}s | "
            f"XGB MAE={self.xgb.metrics_.get('mae', 'N/A'):.2f}"
        )
        return self

    def predict(
        self,
        horizon_days: Optional[int] = None,
        last_known_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Generate blended forecast.

        Returns
        -------
        DataFrame with columns:
          [ds, prophet_yhat, xgb_yhat, ensemble_yhat, yhat_lower, yhat_upper]
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting.")

        horizon = horizon_days or self.horizon_days

        # ── Prophet forecast ─────────────────────────────────────────────────
        prophet_fc = self.prophet.predict(horizon_days=horizon)

        # ── XGBoost forecast (recursive, one step at a time) ─────────────────
        xgb_preds = self._xgb_recursive_forecast(
            last_known_df=last_known_df, horizon=horizon
        )

        # ── Blend ─────────────────────────────────────────────────────────────
        result = prophet_fc.copy()
        result["prophet_yhat"] = result["yhat"].round(2)
        result["xgb_yhat"] = xgb_preds[:len(result)].round(2)
        result["ensemble_yhat"] = (
            self.alpha * result["prophet_yhat"]
            + (1 - self.alpha) * result["xgb_yhat"]
        ).clip(lower=0).round(2)

        # Propagate Prophet's uncertainty intervals
        result["yhat_lower"] = result["yhat_lower"].clip(lower=0).round(2)
        result["yhat_upper"] = result["yhat_upper"].round(2)

        return result[
            ["ds", "prophet_yhat", "xgb_yhat", "ensemble_yhat", "yhat_lower", "yhat_upper"]
        ]

    def _xgb_recursive_forecast(
        self,
        last_known_df: Optional[pd.DataFrame],
        horizon: int,
    ) -> np.ndarray:
        """
        Recursively generate XGBoost predictions by feeding predictions
        back as lag features for subsequent steps.
        """
        if last_known_df is None or len(last_known_df) < 30:
            # Fallback: use XGBoost on the last known rows of training data
            # (stored implicitly; return zeros for safety)
            logger.warning("No last_known_df – XGBoost forecast uses zero fill.")
            return np.zeros(horizon)

        history = last_known_df[
            ["transaction_date", "daily_units", "promo_flag",
             "day_of_week", "month", "quarter"]
        ].copy().sort_values("transaction_date")

        preds = []
        for step in range(horizon):
            last_date = history["transaction_date"].iloc[-1]
            next_date = last_date + pd.Timedelta(days=1)

            # Build feature row
            row = {
                "lag_7d_sales": history["daily_units"].iloc[-7] if len(history) >= 7 else 0,
                "lag_30d_sales": history["daily_units"].iloc[-30] if len(history) >= 30 else 0,
                "rolling_mean_14d": history["daily_units"].tail(14).mean(),
                "rolling_std_7d": history["daily_units"].tail(7).std(),
                "day_of_week": next_date.dayofweek,
                "month": next_date.month,
                "quarter": next_date.quarter,
                "promo_flag": 0.0,
            }
            X_row = pd.DataFrame([row])
            pred = float(self.xgb.predict(X_row)[0])
            preds.append(pred)

            # Append prediction to history
            new_row = pd.DataFrame([{
                "transaction_date": next_date,
                "daily_units": pred,
                "promo_flag": 0.0,
                "day_of_week": next_date.dayofweek,
                "month": next_date.month,
                "quarter": next_date.quarter,
            }])
            history = pd.concat([history, new_row], ignore_index=True)

        return np.array(preds)

    def _log_to_mlflow(self, product_id: str) -> None:
        """Log parameters and metrics to MLflow."""
        try:
            mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
            with mlflow.start_run(
                run_name=f"ensemble_forecast_{product_id}",
                nested=True,
            ):
                mlflow.log_params({
                    "product_id": product_id,
                    "alpha": self.alpha,
                    "horizon_days": self.horizon_days,
                    **self.xgb.params,
                })
                mlflow.log_metrics(self.metrics_)
        except Exception as exc:
            logger.warning(f"MLflow logging failed: {exc}")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.debug(f"Ensemble saved → {path}")

    @classmethod
    def load(cls, path: Path) -> "EnsembleForecaster":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.debug(f"Ensemble loaded ← {path}")
        return obj


# ── Global model registry (loaded once at API startup) ──────────────────────

_FORECAST_REGISTRY: Dict[str, EnsembleForecaster] = {}


def load_forecast_registry(model_dir: Path) -> Dict[str, EnsembleForecaster]:
    """Load all serialized ensemble models from disk into memory."""
    global _FORECAST_REGISTRY
    pattern = list(model_dir.glob("forecast_*.pkl"))
    logger.info(f"Loading {len(pattern)} forecast models from {model_dir}...")
    for p in pattern:
        product_id = p.stem.replace("forecast_", "")
        try:
            _FORECAST_REGISTRY[product_id] = EnsembleForecaster.load(p)
        except Exception as exc:
            logger.warning(f"Could not load {p.name}: {exc}")
    logger.info(f"Forecast registry loaded: {len(_FORECAST_REGISTRY)} products.")
    return _FORECAST_REGISTRY


def get_forecaster(product_id: str) -> Optional[EnsembleForecaster]:
    return _FORECAST_REGISTRY.get(product_id)
