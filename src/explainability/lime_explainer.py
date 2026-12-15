"""
LIME-Style Local Surrogate Explainer (MCA524-5 Unit 3)
Implements a local interpretable model-agnostic surrogate (perturbed neighborhood
weighted Ridge regression) to complement SHAP explanations.
"""

from typing import Any, Callable, Dict, List
import numpy as np
from sklearn.linear_model import Ridge


class LimeLocalExplainer:
    """Model-agnostic local surrogate explainer (LIME algorithm) for tabular predictions."""

    def __init__(self, feature_names: List[str], n_samples: int = 250, kernel_width: float = 1.5, seed: int = 42):
        self.feature_names = feature_names
        self.n_samples = n_samples
        self.kernel_width = kernel_width
        self.rng = np.random.default_rng(seed)

    def explain_instance(
        self,
        X_sample: np.ndarray,
        predict_proba_fn: Callable[[np.ndarray], np.ndarray],
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Fit a weighted Ridge surrogate around X_sample and return top-k feature weights."""
        if X_sample.ndim == 1:
            X_sample = X_sample.reshape(1, -1)

        n_features = X_sample.shape[1]
        noise = self.rng.normal(loc=0.0, scale=0.35, size=(self.n_samples, n_features))
        perturbed = X_sample + noise

        # Compute target probabilities from black-box model
        probs = predict_proba_fn(perturbed)
        if probs.ndim == 2:
            probs = probs[:, 1]

        # Exponential kernel weights based on Euclidean distance from X_sample
        distances = np.linalg.norm(perturbed - X_sample, axis=1)
        weights = np.exp(-(distances ** 2) / (self.kernel_width ** 2))

        surrogate = Ridge(alpha=1.0)
        surrogate.fit(perturbed, probs, sample_weight=weights)
        coefs = surrogate.coef_

        top_indices = np.argsort(np.abs(coefs))[::-1][:top_k]
        explanations: List[Dict[str, Any]] = []
        for idx in top_indices:
            w = float(coefs[idx])
            feat_name = self.feature_names[idx] if idx < len(self.feature_names) else f"feature_{idx}"
            explanations.append({
                "feature_name": feat_name,
                "lime_weight": round(w, 4),
                "direction": "increases_risk" if w > 0 else "decreases_risk",
            })
        return explanations
