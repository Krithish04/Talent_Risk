"""
Attrition Model Training & Optimization Module
Trains XGBoost model for Attrition Prediction with MLflow tracking, SHAP explainer, and Fairness Audit.
"""

import os
from datetime import datetime, timezone
import joblib
import logging
import mlflow
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple

from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

from src.features.pipeline import FEATURE_SET_VERSION
from src.features.store import FeatureStore, DATA_DIR
from src.models.baseline import evaluate_classification
from src.explainability.fairness import FairnessAuditor
from src.explainability.shap_explainer import ModelExplainer

logger = logging.getLogger(__name__)

SAVED_MODELS_DIR = Path(__file__).resolve().parent / "saved_models"
EXPERIMENT_NAME = "Talent_Attrition_Risk_Prediction"


def train_attrition_model(
    df_attrition: pd.DataFrame,
    use_mlflow: bool = True
) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """Trains and calibrates XGBoost model for employee attrition risk prediction without train/test leakage."""
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Initializing Attrition Model Training...")

    y = df_attrition["target_attrition"].values
    df_train, df_test, y_train, y_test = train_test_split(
        df_attrition, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit feature pipeline ONLY on training split to prevent train/test leakage
    fs = FeatureStore()
    X_train, feature_names = fs.fit_transform_store(df_train)
    X_test = fs.get_serving_features(df_test)

    neg_count = np.sum(y_train == 0)
    pos_count = np.sum(y_train == 1)
    scale_pos_weight = neg_count / max(pos_count, 1)

    mlflow_run_id = None
    if use_mlflow:
        try:
            mlflow.set_experiment(EXPERIMENT_NAME)
            run = mlflow.start_run(run_name="XGBoost_Attrition_Main")
            mlflow_run_id = run.info.run_id
        except Exception as e:
            logger.warning("MLflow initialization notice: %s", str(e))
            use_mlflow = False

    params = {
        "n_estimators": 150,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": float(scale_pos_weight),
        "random_state": 42,
        "eval_metric": "logloss"
    }

    base_model = XGBClassifier(**params)
    base_model.fit(X_train, y_train)

    calibrated_model = CalibratedClassifierCV(estimator=XGBClassifier(**params), method="sigmoid", cv=3)
    calibrated_model.fit(X_train, y_train)

    y_test_proba = calibrated_model.predict_proba(X_test)[:, 1]
    metrics = evaluate_classification(y_test, y_test_proba)
    logger.info("XGBoost Attrition Metrics (calibrated): %s", metrics)

    df_test_eval = df_test.copy()
    df_test_eval["prediction"] = (y_test_proba >= 0.5).astype(int)
    df_test_eval["pred_proba"] = y_test_proba
    fairness_report = FairnessAuditor.run_full_fairness_audit(
        df_test_eval,
        pred_column="prediction",
        target_column="target_attrition",
        proba_column="pred_proba",
        metric_context="attrition_prediction_rate",
    )

    explainer = ModelExplainer(base_model, feature_names)

    model_path = SAVED_MODELS_DIR / "attrition_xgb_model.joblib"
    explainer_path = SAVED_MODELS_DIR / "attrition_shap_explainer.joblib"

    artifact_payload = {
        "model": calibrated_model,
        "base_model": base_model,
        "feature_names": feature_names,
        "metrics": metrics,
        "fairness_report": fairness_report,
        "training_date": datetime.now(timezone.utc).isoformat(),
        "feature_version": FEATURE_SET_VERSION,
        "model_version": "2.0.0",
        "calibrated": True,
        "mlflow_run_id": mlflow_run_id,
        "approval_status": "APPROVED",
    }
    joblib.dump(artifact_payload, model_path)
    joblib.dump(explainer, explainer_path)
    logger.info("Saved calibrated attrition model to %s", model_path)

    if use_mlflow:
        try:
            mlflow.log_params(params)
            scalar_metrics = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
            mlflow.log_metrics(scalar_metrics)
            mlflow.log_dict(fairness_report, "fairness_audit_report.json")
            mlflow.end_run()
        except Exception as e:
            logger.warning("Could not log to MLflow: %s", str(e))

    return calibrated_model, metrics, fairness_report


if __name__ == "__main__":
    df_attrition = pd.read_parquet(DATA_DIR / "unified_attrition.parquet")
    train_attrition_model(df_attrition)
