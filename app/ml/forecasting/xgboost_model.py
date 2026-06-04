"""
app/ml/forecasting/xgboost_model.py
─────────────────────────────────────
XGBoost model for demand forecasting using engineered lag/rolling features.
Works as a standalone model and as the residual corrector in the ensemble.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

from app.core.config import settings
from app.core.logging import logger
from app.utils.helpers import mape, smape

# Feature columns used for training
FEATURE_COLS: List[str] = [
    "lag_7d_sales",
    "lag_30d_sales",
    "rolling_mean_14d",
    "rolling_std_7d",
    "day_of_week",
    "month",
    "quarter",
    "promo_flag",
]

TARGET_COL = "daily_units"


class XGBoostForecaster:
    """
    XGBoost-based demand forecaster.

    Uses tabular lag/rolling features to predict next-day demand.
    Supports cross-validation, feature importance, and serialization.
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: int = 5,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        random_state: int = 42,
    ):
        self.params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            tree_method="hist",
            objective="reg:squarederror",
            eval_metric="mae",
        )
        self.model: Optional[xgb.XGBRegressor] = None
        self.feature_cols: List[str] = FEATURE_COLS
        self.is_fitted: bool = False
        self.metrics_: Dict = {}

    def _prepare_xy(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series]:
        available = [c for c in self.feature_cols if c in df.columns]
        X = df[available].copy()
        X["promo_flag"] = X["promo_flag"].astype(float)
        y = df[TARGET_COL].clip(lower=0)
        return X, y

    def fit(
        self,
        df: pd.DataFrame,
        eval_fraction: float = 0.1,
    ) -> "XGBoostForecaster":
        """
        Fit the XGBoost model with time-based train/eval split.

        Parameters
        ----------
        df : DataFrame with feature columns + target
        eval_fraction : fraction of tail data used for early stopping
        """
        df = df.sort_values("transaction_date").dropna(subset=self.feature_cols)
        X, y = self._prepare_xy(df)

        split = int(len(X) * (1 - eval_fraction))
        X_train, X_eval = X.iloc[:split], X.iloc[split:]
        y_train, y_eval = y.iloc[:split], y.iloc[split:]

        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_eval, y_eval)],
            verbose=False,
        )
        self.is_fitted = True

        # Compute metrics on eval set
        preds = self.model.predict(X_eval).clip(min=0)
        self.metrics_ = {
            "mae": float(mean_absolute_error(y_eval, preds)),
            "rmse": float(np.sqrt(mean_squared_error(y_eval, preds))),
            "mape": mape(y_eval.values, preds),
            "smape": smape(y_eval.values, preds),
        }
        logger.debug(
            f"XGBoost fitted | MAE={self.metrics_['mae']:.2f} "
            f"RMSE={self.metrics_['rmse']:.2f} MAPE={self.metrics_['mape']:.2f}%"
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict demand given feature DataFrame."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model must be fitted before predicting.")
        available = [c for c in self.feature_cols if c in X.columns]
        preds = self.model.predict(X[available]).clip(min=0)
        return preds

    def cross_validate(
        self, df: pd.DataFrame, n_splits: int = 5
    ) -> Dict[str, float]:
        """Time-series cross-validation."""
        df = df.sort_values("transaction_date").dropna(subset=self.feature_cols)
        X, y = self._prepare_xy(df)

        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold_maes, fold_rmses, fold_mapes = [], [], []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            m = xgb.XGBRegressor(**self.params)
            m.fit(X.iloc[train_idx], y.iloc[train_idx], verbose=False)
            preds = m.predict(X.iloc[val_idx]).clip(min=0)
            fold_maes.append(mean_absolute_error(y.iloc[val_idx], preds))
            fold_rmses.append(np.sqrt(mean_squared_error(y.iloc[val_idx], preds)))
            fold_mapes.append(mape(y.iloc[val_idx].values, preds))

        cv_results = {
            "cv_mae_mean": float(np.mean(fold_maes)),
            "cv_mae_std": float(np.std(fold_maes)),
            "cv_rmse_mean": float(np.mean(fold_rmses)),
            "cv_mape_mean": float(np.mean(fold_mapes)),
        }
        logger.info(f"XGBoost CV: {cv_results}")
        return cv_results

    def feature_importance(self) -> pd.DataFrame:
        """Return feature importances as a sorted DataFrame."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model must be fitted first.")
        available = [c for c in self.feature_cols if c in (self.model.feature_names_in_ or [])]
        imps = self.model.feature_importances_
        fi = pd.DataFrame(
            {"feature": available[:len(imps)], "importance": imps}
        ).sort_values("importance", ascending=False)
        return fi

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.debug(f"XGBoost model saved → {path}")

    @classmethod
    def load(cls, path: Path) -> "XGBoostForecaster":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.debug(f"XGBoost model loaded ← {path}")
        return obj
