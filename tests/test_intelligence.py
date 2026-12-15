"""
Unit and integration tests for MCA524-5 Applied Machine Intelligence modules:
- WorkforceAutoencoder (Unit 1 & 2)
- Regularized Deep MLP Benchmark (Unit 2)
- QLearningPolicyAgent (Unit 1)
- LimeLocalExplainer (Unit 3)
"""

import numpy as np
from fastapi.testclient import TestClient
from src.models.representation import WorkforceAutoencoder, train_regularized_mlp_benchmark
from src.models.policy_rl import QLearningPolicyAgent
from src.explainability.lime_explainer import LimeLocalExplainer
from src.serving.main import app


def test_workforce_autoencoder_and_mlp_benchmark():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 20))
    y = rng.integers(0, 2, size=120)

    ae = WorkforceAutoencoder(latent_dim=4).fit(X)
    res = ae.score_anomaly(X[0])
    assert len(res["latent_representation"]) == 4
    assert res["reconstruction_mse"] >= 0.0
    assert isinstance(res["is_out_of_distribution"], bool)

    _, metrics = train_regularized_mlp_benchmark(X, y)
    assert "roc_auc" in metrics
    assert "brier_score" in metrics


def test_q_learning_policy_agent():
    agent = QLearningPolicyAgent()
    summary = agent.get_policy_summary()
    assert len(summary) == 4
    assert summary[0]["state"] == "Urgent Retention & Key Talent"
    assert summary[0]["optimal_action"] == "Stay Interview & Compensation Review"


def test_lime_local_explainer():
    rng = np.random.default_rng(7)
    X_sample = rng.normal(size=(1, 5))
    feat_names = ["f0", "f1", "f2", "f3", "f4"]

    def dummy_proba(X):
        p = 1.0 / (1.0 + np.exp(-X[:, 0]))
        return np.column_stack([1.0 - p, p])

    lime = LimeLocalExplainer(feat_names, n_samples=100)
    drivers = lime.explain_instance(X_sample, dummy_proba, top_k=3)
    assert len(drivers) == 3
    assert drivers[0]["feature_name"] == "f0"


def test_intelligence_overview_endpoint():
    client = TestClient(app)
    login = client.post("/api/v1/auth/login", json={"username": "analyst", "password": "Analyst@2026!"})
    assert login.status_code == 200
    token = login.json()["access_token"]

    resp = client.get("/api/v1/intelligence/overview", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    data = resp.json()
    assert "autoencoder" in data
    assert "deep_mlp_benchmark" in data
    assert "q_learning_policy" in data
