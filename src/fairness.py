"""
Fairness evaluation and mitigation utilities for the BRFSS diabetes project.

Includes demographic fairness metrics, group-level performance,
sample reweighing and threshold-based mitigation.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import recall_score, f1_score, confusion_matrix

from fairlearn.metrics import (
    demographic_parity_difference,
    equal_opportunity_difference,
    equalized_odds_difference,
    MetricFrame,
    selection_rate,
)

from fairlearn.postprocessing import ThresholdOptimizer


# ---------------------------------------------------------
# Metric primitives
# ---------------------------------------------------------

def false_positive_rate(y_true, y_pred):
    """Calculate FPR = FP / (FP + TN)."""
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    denom = fp + tn
    return 0.0 if denom == 0 else fp / denom


def recall_c1(y_true, y_pred):
    """Calculate TPR (recall for class 1)."""
    return recall_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )


# ---------------------------------------------------------
# Fairness table builder
# ---------------------------------------------------------

def fairness_tables(model_name, y_pred, y_test, groups, group_label):
    """
    Calculate overall fairness differences and group-level metrics.

    Returns
    -------
    tuple
        Overall fairness metrics and group-level metrics.
    """
    overall = pd.DataFrame({
        "DPD": [
            demographic_parity_difference(
                y_test, y_pred, sensitive_features=groups
            )
        ],
        "EOD": [
            equal_opportunity_difference(
                y_test, y_pred, sensitive_features=groups
            )
        ],
        "EOdds": [
            equalized_odds_difference(
                y_test, y_pred, sensitive_features=groups
            )
        ],
    }, index=[model_name]).round(3)

    mf = MetricFrame(
        metrics={
            "SR": selection_rate,
            "TPR": recall_c1,
            "FPR": false_positive_rate,
        },
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=groups,
    )

    by_group = mf.by_group.copy().round(3)
    by_group.index.name = group_label
    by_group.columns = pd.MultiIndex.from_product(
        [[model_name], by_group.columns]
    )

    return overall, by_group


def run_fairness(predictions_dict, y_test, groups, group_label):
    """
    Run fairness analysis for multiple models.
    """
    summaries, bygroup = [], []

    for name, y_pred in predictions_dict.items():
        summary, group_metrics = fairness_tables(
            name, y_pred, y_test, groups, group_label
        )

        summaries.append(summary)
        bygroup.append(group_metrics)

    return (
        pd.concat(summaries).round(3),
        pd.concat(bygroup, axis=1).round(3),
    )


# ---------------------------------------------------------
# Threshold tuning: Macro F1
# ---------------------------------------------------------

def best_threshold_macro(y_true, probabilities):
    """
    Search for a threshold maximising Macro F1.

    Uses a grid from 0.10 to 0.90 with 33 candidate thresholds.
    Intended for validation data, not the test set.
    """
    grid = np.linspace(0.10, 0.90, 33)

    best_threshold = 0.5
    best_value = -1.0

    for threshold in grid:
        y_pred = (probabilities >= threshold).astype(int)

        value = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

        if value > best_value:
            best_threshold = threshold
            best_value = value

    return best_threshold, best_value


# ---------------------------------------------------------
# Fairlearn ThresholdOptimizer
# ---------------------------------------------------------

def run_threshold_optimizer(
    estimator,
    X_train,
    y_train,
    sensitive_train,
    X_test,
    sensitive_test,
    constraint="true_positive_rate_parity",
    objective="balanced_accuracy_score",
):
    """
    Apply Fairlearn ThresholdOptimizer to a pre-fitted estimator.

    The estimator is assumed to have already been fitted.
    """
    optimizer = ThresholdOptimizer(
        estimator=estimator,
        constraints=constraint,
        objective=objective,
        predict_method="predict_proba",
        prefit=True,
    )

    optimizer.fit(
        X_train,
        y_train,
        sensitive_features=sensitive_train,
    )

    return optimizer.predict(
        X_test,
        sensitive_features=sensitive_test,
    )


# ---------------------------------------------------------
# Reweighing
# ---------------------------------------------------------

def compute_reweigh_weights(y, sensitive_features):
    """
    Calculate sample weights using the reweighing formula.

    Formula:
        w(group, label) = P(group) * P(label) / P(group, label)

    Reference:
        Kamiran, F. & Calders, T. (2012).
        Data preprocessing techniques for classification
        without discrimination.
        Knowledge and Information Systems, 33(1), 1-33.
    """
    y_array = np.array(y)
    sensitive_array = np.array(sensitive_features)

    weights = np.ones(len(y_array))

    for group_value in np.unique(sensitive_array):
        for label_value in np.unique(y_array):

            mask = (
                (sensitive_array == group_value)
                & (y_array == label_value)
            )

            p_group = np.mean(sensitive_array == group_value)
            p_label = np.mean(y_array == label_value)
            p_group_label = np.mean(mask)

            if p_group_label > 0:
                weights[mask] = (
                    p_group * p_label / p_group_label
                )

    return weights
