"""
Evaluation utilities for the BRFSS diabetes fairness project.

Provides overall model performance, class-specific performance,
and confusion-matrix summaries.
"""

import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def c0_precision(tn, fp, fn, tp):
    """Negative predictive value (precision for class 0)."""
    return 0.0 if (tn + fn) == 0 else tn / (tn + fn)


def c0_recall(tn, fp, fn, tp):
    """Specificity (recall for class 0)."""
    return 0.0 if (tn + fp) == 0 else tn / (tn + fp)


def c0_f1(precision, recall):
    """Calculate F1 score for class 0."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def performance_tables(predictions_dict, y_test):
    """
    Generate overall, class-1 and class-0 performance tables.

    Parameters
    ----------
    predictions_dict : dict
        Dictionary containing model names and their predictions.
    y_test : array-like
        True test labels.

    Returns
    -------
    tuple
        Overall performance, class-1 performance and class-0
        performance DataFrames.
    """
    overall_rows, c1_rows, c0_rows = [], [], []

    for name, y_pred in predictions_dict.items():
        tn, fp, fn, tp = confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).ravel()

        precision_c0 = c0_precision(tn, fp, fn, tp)
        recall_c0 = c0_recall(tn, fp, fn, tp)

        overall_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision (Weighted)": precision_score(
                y_test, y_pred, average="weighted", zero_division=0
            ),
            "F1 (Weighted)": f1_score(
                y_test, y_pred, average="weighted", zero_division=0
            ),
            "Precision (Macro)": precision_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "F1 (Macro)": f1_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
        })

        c1_rows.append({
            "Model": name,
            "Precision C1": precision_score(
                y_test, y_pred, pos_label=1, zero_division=0
            ),
            "Recall C1": recall_score(
                y_test, y_pred, pos_label=1, zero_division=0
            ),
            "F1 C1": f1_score(
                y_test, y_pred, pos_label=1, zero_division=0
            ),
        })

        c0_rows.append({
            "Model": name,
            "Precision C0": precision_c0,
            "Recall C0": recall_c0,
            "F1 C0": c0_f1(precision_c0, recall_c0),
        })

    order = (
        pd.DataFrame(overall_rows)
        .sort_values("F1 (Weighted)", ascending=False)["Model"]
        .tolist()
    )

    df_overall = (
        pd.DataFrame(overall_rows)
        .set_index("Model")
        .loc[order]
        .round(3)
    )

    df_c1 = (
        pd.DataFrame(c1_rows)
        .set_index("Model")
        .loc[order]
        .round(3)
    )

    df_c0 = (
        pd.DataFrame(c0_rows)
        .set_index("Model")
        .loc[order]
        .round(3)
    )

    return df_overall, df_c1, df_c0


def cm_counts_table(predictions_dict, y_test):
    """
    Generate confusion-matrix counts for each model.

    Returns TP, TN, FP, FN, total, sensitivity and FPR.
    """
    rows = []

    for name, y_pred in predictions_dict.items():
        tn, fp, fn, tp = confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).ravel()

        rows.append({
            "Model": name,
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "Total": int(tp + tn + fp + fn),
            "TPR (Sensitivity)": round(
                tp / (tp + fn) if (tp + fn) > 0 else 0, 3
            ),
            "FPR": round(
                fp / (fp + tn) if (fp + tn) > 0 else 0, 3
            ),
        })

    return pd.DataFrame(rows).set_index("Model")
