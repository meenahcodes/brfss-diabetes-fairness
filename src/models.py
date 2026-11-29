"""
Model definitions for the BRFSS diabetes prediction project.
"""

from collections import Counter

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import xgboost as xgb


def get_baseline_models():
    """
    Return baseline models without class-imbalance adjustments.
    """
    return {
        "Random Forest": RandomForestClassifier(
            random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),
        "XGBoost": xgb.XGBClassifier(
            eval_metric="logloss",
            random_state=42
        ),
    }


def get_class_weighted_models(y_train):
    """
    Return models adjusted for class imbalance.

    XGBoost uses the negative-to-positive class ratio
    as scale_pos_weight.
    """
    counts = Counter(y_train)
    scale_pos_weight = counts[0] / counts[1]

    return {
        "Random Forest": RandomForestClassifier(
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ),
        "XGBoost": xgb.XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42
        ),
    }


def make_eg_estimators(y_train):
    """
    Return fresh class-weighted estimators for
    Fairlearn ExponentiatedGradient.
    """
    return get_class_weighted_models(y_train)
