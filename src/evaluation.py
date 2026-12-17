"""
Model Evaluation and Metrics Module
Computes Precision, Fraud Recall, F1-Score, PR-AUC, ROC-AUC,
and False Positive Rate (FPR = FP / (FP + TN)).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_predictions(y_true, y_pred, y_prob):
    """Computes fraud-detection classification and ranking metrics."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        pr_auc = average_precision_score(y_true, y_prob)
    except Exception:
        pr_auc = np.nan

    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except Exception:
        roc_auc = np.nan

    return {
        "Recall": float(recall),
        "Precision": float(precision),
        "F1-Score": float(f1),
        "PR-AUC": float(pr_auc),
        "False Positive Rate (FPR)": float(fpr),
        "ROC-AUC": float(roc_auc),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
    }


def generate_comparison_table(results_dict):
    """Formats model evaluation results into an ordered DataFrame."""
    df = pd.DataFrame(results_dict).T
    cols = [
        "Recall",
        "Precision",
        "F1-Score",
        "PR-AUC",
        "False Positive Rate (FPR)",
        "ROC-AUC",
        "TP",
        "FP",
        "FN",
        "TN",
    ]
    return df[[c for c in cols if c in df.columns]]
