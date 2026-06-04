"""
app/ml/churn/lgbm_classifier.py
─────────────────────────────────
LightGBM binary classifier for customer churn prediction.

Features:
  - days_since_last_order
  - order_freq_trend        (late orders - early orders)
  - basket_size_delta       (late basket - early basket)
  - refund_rate             (returns / total orders)
  - order_count_early       (activity in first half)
  - order_count_late        (activity in second half)
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from app.core.config import settings
from app.core.logging import logger

CHURN_FEATURES: List[str] = [
    "days_since_last_order",
    "order_count_early",
    "order_count_late",
    "order_freq_trend",
    "basket_early",
    "basket_late",
    "basket_size_delta",
    "refund_rate",
]

TARGET_COL = "is_churned"


class ChurnClassifier:
    """
    LightGBM binary classifier for customer churn.

    Outputs both probability scores and binary labels.
    Includes SHAP-compatible feature importance.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        max_depth: int = 7,
        learning_rate: float = 0.03,
        num_leaves: int = 63,
        min_child_samples: int = 20,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        class_weight: str = "balanced",
        threshold: float = None,
        random_state: int = 42,
    ):
        self.lgb_params = dict(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            class_weight=class_weight,
            random_state=random_state,
            verbosity=-1,
            n_jobs=-1,
        )
        self.threshold = threshold or settings.CHURN_THRESHOLD
        self.model: Optional[lgb.LGBMClassifier] = None
        self.feature_cols: List[str] = CHURN_FEATURES
        self.is_fitted: bool = False
        self.metrics_: Dict = {}

    def _prepare(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        available = [c for c in self.feature_cols if c in df.columns]
        X = df[available].fillna(0).copy()
        y = df[TARGET_COL].astype(int) if TARGET_COL in df.columns else None
        return X, y

    def fit(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        log_mlflow: bool = True,
    ) -> "ChurnClassifier":
        """
        Train the churn classifier.

        Parameters
        ----------
        df   : DataFrame with churn feature columns + 'is_churned' label
        test_size : fraction held out for evaluation
        """
        X, y = self._prepare(df)
        if y is None:
            raise ValueError("Training data must contain 'is_churned' column.")

        # Time-based split (use tail as test)
        split = int(len(X) * (1 - test_size))
        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        logger.info(
            f"Churn training: {len(X_train):,} train / {len(X_test):,} test | "
            f"churn rate={y_train.mean():.3f}"
        )

        self.model = lgb.LGBMClassifier(**self.lgb_params)
        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_test, y_test)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
        )
        self.is_fitted = True

        # Evaluate
        proba = self.model.predict_proba(X_test)[:, 1]
        preds = (proba >= self.threshold).astype(int)

        self.metrics_ = {
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "avg_precision": float(average_precision_score(y_test, proba)),
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "threshold": self.threshold,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "churn_rate_train": float(y_train.mean()),
        }

        logger.info(
            f"Churn model | AUC={self.metrics_['roc_auc']:.4f} "
            f"F1={self.metrics_['f1']:.4f} "
            f"Precision={self.metrics_['precision']:.4f} "
            f"Recall={self.metrics_['recall']:.4f}"
        )

        if log_mlflow:
            self._log_to_mlflow()

        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return churn probabilities (0–1) for each customer."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model not fitted.")
        X, _ = self._prepare(df)
        return self.model.predict_proba(X)[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return binary churn predictions using self.threshold."""
        proba = self.predict_proba(df)
        return (proba >= self.threshold).astype(int)

    def predict_with_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return DataFrame with customer_id, churn_probability, is_at_risk.
        """
        proba = self.predict_proba(df)
        result = df[["customer_id"]].copy() if "customer_id" in df.columns else pd.DataFrame()
        result["churn_probability"] = proba.round(4)
        result["is_at_risk"] = (proba >= self.threshold).astype(bool)
        result["risk_tier"] = pd.cut(
            proba,
            bins=[0, 0.3, 0.6, 1.0],
            labels=["Low", "Medium", "High"],
            include_lowest=True,
        )
        return result

    def cross_validate(self, df: pd.DataFrame, n_splits: int = 5) -> Dict:
        """Stratified k-fold cross-validation."""
        X, y = self._prepare(df)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        aucs, f1s = [], []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            m = lgb.LGBMClassifier(**self.lgb_params)
            m.fit(X.iloc[train_idx], y.iloc[train_idx])
            proba = m.predict_proba(X.iloc[val_idx])[:, 1]
            aucs.append(roc_auc_score(y.iloc[val_idx], proba))
            preds = (proba >= self.threshold).astype(int)
            f1s.append(f1_score(y.iloc[val_idx], preds, zero_division=0))

        cv_results = {
            "cv_auc_mean": float(np.mean(aucs)),
            "cv_auc_std": float(np.std(aucs)),
            "cv_f1_mean": float(np.mean(f1s)),
            "cv_f1_std": float(np.std(f1s)),
        }
        logger.info(f"Churn CV: {cv_results}")
        return cv_results

    def feature_importance(self) -> pd.DataFrame:
        """Return feature importances."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model not fitted.")
        available = [c for c in self.feature_cols]
        imps = self.model.feature_importances_
        fi = pd.DataFrame({
            "feature": available[:len(imps)],
            "importance": imps,
        }).sort_values("importance", ascending=False)
        return fi

    def _log_to_mlflow(self) -> None:
        try:
            mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
            with mlflow.start_run(run_name="churn_lgbm", nested=True):
                mlflow.log_params({**self.lgb_params, "threshold": self.threshold})
                mlflow.log_metrics(self.metrics_)
        except Exception as exc:
            logger.warning(f"MLflow logging failed: {exc}")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.debug(f"Churn model saved → {path}")

    @classmethod
    def load(cls, path: Path) -> "ChurnClassifier":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.debug(f"Churn model loaded ← {path}")
        return obj


# ── Singleton loader ─────────────────────────────────────────────────────────
_churn_model: Optional[ChurnClassifier] = None


def get_churn_model(model_dir: Optional[Path] = None) -> Optional[ChurnClassifier]:
    global _churn_model
    if _churn_model is None:
        path = (model_dir or settings.model_path) / "churn_lgbm.pkl"
        if path.exists():
            _churn_model = ChurnClassifier.load(path)
        else:
            logger.warning(f"Churn model not found at {path}")
    return _churn_model
