"""
Representation Learning & Deep MLP Benchmark Module (MCA524-5 Unit 1 & Unit 2)
Implements:
1. Autoencoder (bottleneck MLP) for latent space representation & out-of-distribution anomaly detection.
2. Regularized Deep MLPClassifier (L2 weight decay + early stopping) for tabular representation learning.
"""

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.model_selection import train_test_split
from src.models.baseline import evaluate_classification

logger = logging.getLogger(__name__)


class WorkforceAutoencoder:
    """
    Bottleneck Autoencoder (20 -> 12 -> 4 -> 12 -> 20) using scikit-learn MLPRegressor.
    Learns a compact 4D latent representation of employee profiles and flags
    out-of-distribution profiles via reconstruction MSE.
    """

    def __init__(self, latent_dim: int = 4, random_state: int = 42):
        self.latent_dim = latent_dim
        self.model = MLPRegressor(
            hidden_layer_sizes=(12, latent_dim, 12),
            activation="relu",
            alpha=1e-3,  # L2 sparsity/regularization
            max_iter=150,
            early_stopping=True,
            random_state=random_state,
        )
        self.threshold_95_: float = 0.0
        self.is_fitted_: bool = False

    def fit(self, X: np.ndarray) -> "WorkforceAutoencoder":
        """Fit autoencoder to reconstruct input feature vectors X -> X."""
        self.model.fit(X, X)
        recon = self.model.predict(X)
        errors = np.mean((X - recon) ** 2, axis=1)
        self.threshold_95_ = float(np.percentile(errors, 95))
        self.is_fitted_ = True
        logger.info("WorkforceAutoencoder fitted. 95th-percentile reconstruction MSE: %.4f", self.threshold_95_)
        return self

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Compute per-sample reconstruction MSE."""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        recon = self.model.predict(X)
        return np.mean((X - recon) ** 2, axis=1)

    def encode_latent(self, X: np.ndarray) -> np.ndarray:
        """Forward pass through the first two hidden layers to extract 4D latent vector."""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        h1 = np.maximum(0.0, X @ self.model.coefs_[0] + self.model.intercepts_[0])
        z = np.maximum(0.0, h1 @ self.model.coefs_[1] + self.model.intercepts_[1])
        return z

    def score_anomaly(self, X: np.ndarray) -> Dict[str, Any]:
        """Return latent embedding and anomaly flag for a single sample."""
        err = float(self.reconstruction_error(X)[0])
        z = self.encode_latent(X)[0]
        return {
            "reconstruction_mse": round(err, 4),
            "anomaly_threshold_p95": round(self.threshold_95_, 4),
            "is_out_of_distribution": bool(err > self.threshold_95_),
            "latent_representation": [round(float(v), 4) for v in z],
        }


def train_regularized_mlp_benchmark(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
) -> Tuple[MLPClassifier, Dict[str, Any]]:
    """
    Train a regularized Deep Feedforward Neural Network (MLPClassifier)
    with L2 regularization (alpha=0.01) and early stopping for Unit 2 benchmarking.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=0.01,
        early_stopping=True,
        max_iter=200,
        random_state=random_state,
    )
    mlp.fit(X_train, y_train)
    y_proba = mlp.predict_proba(X_test)[:, 1]
    metrics = evaluate_classification(y_test, y_proba)
    return mlp, metrics
