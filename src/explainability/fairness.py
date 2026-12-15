"""
Bias & Fairness Audit Module
Calculates Disparate Impact Ratio and Demographic Parity metrics across protected groups.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.metrics import precision_score, recall_score, roc_auc_score

logger = logging.getLogger(__name__)

DISPARATE_IMPACT_THRESHOLD = 0.80
MIN_SUBGROUP_SAMPLE_SIZE = 30


class FairnessAuditor:
    """Audits machine learning predictions for algorithmic bias and disparate impact."""

    @staticmethod
    def _subgroup_metrics(
        df_sub: pd.DataFrame,
        pred_column: str,
        target_column: Optional[str],
        proba_column: Optional[str],
    ) -> Dict[str, Any]:
        """Compute subgroup classification metrics when ground-truth target is available."""
        if not target_column or target_column not in df_sub.columns:
            return {}
        y_true = df_sub[target_column].dropna()
        if len(y_true) == 0 or y_true.nunique() < 2:
            return {}
        idx = y_true.index
        y_pred = df_sub.loc[idx, pred_column].astype(int)
        res: Dict[str, Any] = {
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        }
        if proba_column and proba_column in df_sub.columns:
            try:
                res["roc_auc"] = round(float(roc_auc_score(y_true, df_sub.loc[idx, proba_column])), 4)
            except Exception:
                pass
        return res

    @staticmethod
    def audit_disparate_impact(
        df_eval: pd.DataFrame,
        protected_column: str,
        unprivileged_value: str,
        privileged_value: str,
        pred_column: str = "prediction",
        target_column: Optional[str] = None,
        proba_column: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Calculates Disparate Impact Ratio and subgroup metrics for a protected feature."""
        missing_count = int(df_eval[protected_column].isna().sum()) if protected_column in df_eval.columns else len(df_eval)
        df_unpriv = df_eval[df_eval[protected_column] == unprivileged_value]
        df_priv = df_eval[df_eval[protected_column] == privileged_value]

        unpriv_count = len(df_unpriv)
        priv_count = len(df_priv)

        if unpriv_count == 0 or priv_count == 0:
            logger.warning("Insufficient samples to evaluate fairness for %s.", protected_column)
            return {
                "protected_feature": protected_column,
                "unprivileged_group": unprivileged_value,
                "privileged_group": privileged_value,
                "unprivileged_count": unpriv_count,
                "privileged_count": priv_count,
                "missing_count": missing_count,
                "disparate_impact": 1.0,
                "disparate_impact_ratio": 1.0,
                "status": "SKIPPED",
                "insufficient_sample_warning": True,
                "passed_fairness_audit": True,
            }

        rate_unpriv = float(df_unpriv[pred_column].mean())
        rate_priv = float(df_priv[pred_column].mean())
        disparate_impact = 1.0 if rate_priv == 0 else rate_unpriv / rate_priv
        passed = disparate_impact >= DISPARATE_IMPACT_THRESHOLD
        insufficient = unpriv_count < MIN_SUBGROUP_SAMPLE_SIZE or priv_count < MIN_SUBGROUP_SAMPLE_SIZE

        report: Dict[str, Any] = {
            "protected_feature": protected_column,
            "unprivileged_group": unprivileged_value,
            "privileged_group": privileged_value,
            "unprivileged_count": unpriv_count,
            "privileged_count": priv_count,
            "missing_count": missing_count,
            "unprivileged_selection_rate": round(rate_unpriv, 4),
            "privileged_selection_rate": round(rate_priv, 4),
            "disparate_impact_ratio": round(float(disparate_impact), 4),
            "threshold": DISPARATE_IMPACT_THRESHOLD,
            "insufficient_sample_warning": insufficient,
            "passed_fairness_audit": bool(passed),
        }

        unpriv_perf = FairnessAuditor._subgroup_metrics(df_unpriv, pred_column, target_column, proba_column)
        priv_perf = FairnessAuditor._subgroup_metrics(df_priv, pred_column, target_column, proba_column)
        if unpriv_perf or priv_perf:
            report["subgroup_performance"] = {
                unprivileged_value: unpriv_perf,
                privileged_value: priv_perf,
            }

        if not passed:
            logger.warning(
                "FAIRNESS VIOLATION DETECTED for %s! Disparate Impact = %.4f (Threshold: %.2f)",
                protected_column, disparate_impact, DISPARATE_IMPACT_THRESHOLD,
            )
        else:
            logger.info("Fairness audit passed for %s. Disparate Impact = %.4f", protected_column, disparate_impact)

        return report

    @classmethod
    def run_full_fairness_audit(
        cls,
        df_eval: pd.DataFrame,
        pred_column: str = "prediction",
        target_column: Optional[str] = None,
        proba_column: Optional[str] = None,
        metric_context: str = "selection_rate",
    ) -> Dict[str, Any]:
        """Runs audit across Gender, Age, and Intersectional subgroups."""
        audits: List[Dict[str, Any]] = []

        if "gender" in df_eval.columns:
            audits.append(
                cls.audit_disparate_impact(
                    df_eval,
                    protected_column="gender",
                    unprivileged_value="Female",
                    privileged_value="Male",
                    pred_column=pred_column,
                    target_column=target_column,
                    proba_column=proba_column,
                )
            )

        df_eval_copy = df_eval.copy()
        if "age" in df_eval_copy.columns:
            df_eval_copy["age_group"] = np.where(df_eval_copy["age"] < 30, "<30", ">=30")
            audits.append(
                cls.audit_disparate_impact(
                    df_eval_copy,
                    protected_column="age_group",
                    unprivileged_value="<30",
                    privileged_value=">=30",
                    pred_column=pred_column,
                    target_column=target_column,
                    proba_column=proba_column,
                )
            )

        if "gender" in df_eval_copy.columns and "age_group" in df_eval_copy.columns:
            df_eval_copy["intersectional_group"] = (
                df_eval_copy["gender"].astype(str) + " | " + df_eval_copy["age_group"].astype(str)
            )
            audits.append(
                cls.audit_disparate_impact(
                    df_eval_copy,
                    protected_column="intersectional_group",
                    unprivileged_value="Female | <30",
                    privileged_value="Male | >=30",
                    pred_column=pred_column,
                    target_column=target_column,
                    proba_column=proba_column,
                )
            )

        all_passed = all(a.get("passed_fairness_audit", True) for a in audits)
        has_warnings = (not all_passed) or any(a.get("insufficient_sample_warning", False) for a in audits)

        return {
            "metric_context": metric_context,
            "overall_fairness_passed": all_passed,
            "has_warnings": has_warnings,
            "threshold": DISPARATE_IMPACT_THRESHOLD,
            "legal_disclaimer": (
                "The 80% Disparate Impact Ratio is an empirical screening threshold and does not constitute "
                "proof of legal compliance. Protected attributes are excluded from model training features."
            ),
            "subgroup_audits": audits,
        }
