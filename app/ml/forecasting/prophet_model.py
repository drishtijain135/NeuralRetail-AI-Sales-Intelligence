"""
app/ml/forecasting/prophet_model.py
─────────────────────────────────────
Facebook Prophet wrapper for per-product demand forecasting.
Handles training, serialization, and prediction.
"""

import pickle
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
from prophet import Prophet

from app.core.config import settings
from app.core.logging import logger


class ProphetForecaster:
    """
    Wraps Prophet for retail demand forecasting.

    Prophet handles:
      - Trend + weekly + yearly seasonality
      - Holiday / promotion regressors
      - Automatic change-point detection
    """

    def __init__(
        self,
        seasonality_mode: str = "multiplicative",
        yearly_seasonality: bool = True,
        weekly_seasonality: bool = True,
        daily_seasonality: bool = False,
        changepoint_prior_scale: float = 0.05,
    ):
        self.seasonality_mode = seasonality_mode
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale
        self.model: Optional[Prophet] = None
        self.is_fitted: bool = False

    def _build_model(self) -> Prophet:
        return Prophet(
            seasonality_mode=self.seasonality_mode,
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            changepoint_prior_scale=self.changepoint_prior_scale,
        ).add_regressor("promo_flag")

    def fit(self, df: pd.DataFrame) -> "ProphetForecaster":
        """
        Fit Prophet model.

        Parameters
        ----------
        df : DataFrame with columns [transaction_date, daily_units, promo_flag]
        """
        prophet_df = df.rename(
            columns={"transaction_date": "ds", "daily_units": "y"}
        )[["ds", "y", "promo_flag"]].copy()

        prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])
        prophet_df["y"] = prophet_df["y"].clip(lower=0)
        prophet_df["promo_flag"] = prophet_df["promo_flag"].astype(float)

        self.model = self._build_model()
        self.model.fit(prophet_df)
        self.is_fitted = True
        logger.debug("Prophet model fitted.")
        return self

    def predict(
        self,
        horizon_days: int = 30,
        future_promo: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        """
        Generate forecasts for the next `horizon_days` days.

        Returns DataFrame with [ds, yhat, yhat_lower, yhat_upper].
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model must be fitted before predicting.")

        future = self.model.make_future_dataframe(periods=horizon_days, freq="D")
        future["promo_flag"] = 0.0

        if future_promo is not None:
            future.loc[future.index[-horizon_days:], "promo_flag"] = (
                future_promo.values[:horizon_days]
            )

        forecast = self.model.predict(future)
        forecast["yhat"] = forecast["yhat"].clip(lower=0)
        forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0)
        forecast["yhat_upper"] = forecast["yhat_upper"].clip(lower=0)

        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(horizon_days)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.debug(f"Prophet model saved → {path}")

    @classmethod
    def load(cls, path: Path) -> "ProphetForecaster":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.debug(f"Prophet model loaded ← {path}")
        return obj


def train_prophet_for_product(
    daily_demand: pd.DataFrame,
    product_id: str,
    min_observations: int = 90,
) -> Optional[ProphetForecaster]:
    """
    Train a Prophet model for a single product.
    Returns None if insufficient data.
    """
    df = daily_demand[daily_demand["product_id"] == product_id].copy()
    df = df.sort_values("transaction_date")

    if len(df) < min_observations:
        logger.warning(f"Skipping Prophet for {product_id}: only {len(df)} rows.")
        return None

    forecaster = ProphetForecaster()
    try:
        forecaster.fit(df)
    except Exception as exc:
        logger.error(f"Prophet fit failed for {product_id}: {exc}")
        return None

    return forecaster
