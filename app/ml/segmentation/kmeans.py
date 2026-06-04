"""
app/ml/segmentation/kmeans.py
──────────────────────────────
KMeans clustering on RFM + behavioral features.
Complements the rule-based RFM segments with data-driven clusters.
"""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import mlflow
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from app.core.config import settings
from app.core.logging import logger

CLUSTER_FEATURES: List[str] = [
    "recency_days",
    "purchase_frequency",
    "avg_order_value",
    "total_spend",
]

CLUSTER_NAMES = {
    0: "High-Value Active",
    1: "Mid-Tier Regular",
    2: "Low-Spend Occasional",
    3: "Dormant High-Value",
    4: "New Explorers",
}


class CustomerKMeans:
    """
    KMeans clustering for customer segmentation.

    Pipeline:
      1. Scale features with StandardScaler
      2. Fit KMeans with k chosen by elbow / silhouette
      3. Assign cluster labels + descriptive names
    """

    def __init__(self, n_clusters: int = 5, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model: Optional[KMeans] = None
        self.feature_cols: List[str] = CLUSTER_FEATURES
        self.cluster_centers_: Optional[pd.DataFrame] = None
        self.metrics_: Dict = {}
        self.is_fitted: bool = False

    def fit(
        self,
        rfm_df: pd.DataFrame,
        log_mlflow: bool = True,
    ) -> "CustomerKMeans":
        """
        Fit KMeans on RFM features.

        Parameters
        ----------
        rfm_df : DataFrame with RFM feature columns
        """
        available = [c for c in self.feature_cols if c in rfm_df.columns]
        X = rfm_df[available].fillna(0).values

        # Scale
        X_scaled = self.scaler.fit_transform(X)

        # Fit KMeans
        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
            max_iter=300,
        )
        self.model.fit(X_scaled)
        self.is_fitted = True

        # Evaluation metrics
        labels = self.model.labels_
        self.metrics_ = {
            "inertia": float(self.model.inertia_),
            "silhouette_score": float(silhouette_score(X_scaled, labels, sample_size=5000)),
            "davies_bouldin_score": float(davies_bouldin_score(X_scaled, labels)),
            "n_clusters": self.n_clusters,
        }

        # Cluster centers in original scale
        centers_scaled = self.model.cluster_centers_
        centers_orig = self.scaler.inverse_transform(centers_scaled)
        self.cluster_centers_ = pd.DataFrame(
            centers_orig, columns=available
        )
        self.cluster_centers_["cluster"] = range(self.n_clusters)

        logger.info(
            f"KMeans fitted | k={self.n_clusters} "
            f"silhouette={self.metrics_['silhouette_score']:.4f} "
            f"DB={self.metrics_['davies_bouldin_score']:.4f}"
        )

        if log_mlflow:
            self._log_to_mlflow()

        return self

    def predict(self, rfm_df: pd.DataFrame) -> np.ndarray:
        """Assign cluster labels to new customers."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model not fitted.")
        available = [c for c in self.feature_cols if c in rfm_df.columns]
        X = rfm_df[available].fillna(0).values
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def transform(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        """Add cluster label and name columns to rfm_df."""
        df = rfm_df.copy()
        df["cluster"] = self.predict(rfm_df)
        df["cluster_name"] = df["cluster"].map(
            lambda c: CLUSTER_NAMES.get(c, f"Cluster {c}")
        )
        return df

    def find_optimal_k(
        self,
        rfm_df: pd.DataFrame,
        k_range: range = range(2, 11),
    ) -> pd.DataFrame:
        """
        Compute elbow curve (inertia) and silhouette scores for k in k_range.
        Useful for choosing the optimal number of clusters.
        """
        available = [c for c in self.feature_cols if c in rfm_df.columns]
        X_scaled = self.scaler.fit_transform(rfm_df[available].fillna(0).values)

        results = []
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=5)
            km.fit(X_scaled)
            sil = silhouette_score(X_scaled, km.labels_, sample_size=3000)
            results.append({
                "k": k,
                "inertia": km.inertia_,
                "silhouette": sil,
            })
            logger.debug(f"k={k}: inertia={km.inertia_:.1f}, silhouette={sil:.4f}")

        return pd.DataFrame(results)

    def cluster_profile(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute per-cluster statistics for profiling.
        """
        df = self.transform(rfm_df)
        profile = (
            df.groupby("cluster_name")[self.feature_cols + ["rfm_score"]]
            .agg(["mean", "median", "count"])
            .round(2)
        )
        return profile

    def _log_to_mlflow(self) -> None:
        try:
            mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME)
            with mlflow.start_run(run_name="kmeans_segmentation", nested=True):
                mlflow.log_params({"n_clusters": self.n_clusters, "random_state": self.random_state})
                mlflow.log_metrics(self.metrics_)
        except Exception as exc:
            logger.warning(f"MLflow logging failed: {exc}")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.debug(f"KMeans saved → {path}")

    @classmethod
    def load(cls, path: Path) -> "CustomerKMeans":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.debug(f"KMeans loaded ← {path}")
        return obj
