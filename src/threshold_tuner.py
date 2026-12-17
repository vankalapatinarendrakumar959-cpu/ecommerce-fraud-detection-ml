"""
Adaptive Decision Threshold Optimization Module
Scans validation thresholds to maximize Fraud Recall subject to a strict
False-Positive Rate (FPR) constraint (e.g. FPR <= 1.0%).
"""

import numpy as np
import pandas as pd


def scan_thresholds(y_true, y_prob, thresholds=None):
    """Vectorized scan of Precision, Recall, F1, and FPR across probability thresholds."""
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.99, 99)

    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob)

    pos_mask = y_true_arr == 1
    neg_mask = y_true_arr == 0
    total_pos = int(np.sum(pos_mask))
    total_neg = int(np.sum(neg_mask))

    records = []
    for t in thresholds:
        pred_pos = y_prob_arr >= t
        tp = int(np.sum(pred_pos & pos_mask))
        fp = int(np.sum(pred_pos & neg_mask))
        fn = total_pos - tp
        tn = total_neg - fp

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        records.append({
            "threshold": round(float(t), 4),
            "recall": float(rec),
            "precision": float(prec),
            "f1_score": float(f1),
            "fpr": float(fpr),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        })

    return pd.DataFrame(records)


def optimize_threshold_fpr_constrained(y_val, y_val_prob, max_fpr=0.01):
    """Finds the validation threshold maximizing Fraud Recall while keeping FPR <= max_fpr."""
    df_scan = scan_thresholds(y_val, y_val_prob)
    valid = df_scan[df_scan["fpr"] <= max_fpr]

    if len(valid) == 0:
        best_row = df_scan.sort_values(by=["fpr", "recall"], ascending=[True, False]).iloc[0]
    else:
        best_row = valid.sort_values(by=["recall", "precision"], ascending=[False, False]).iloc[0]

    return {
        "strategy": f"FPR-Constrained (FPR <= {max_fpr * 100:.1f}%)",
        "optimal_threshold": float(best_row["threshold"]),
        "val_recall": float(best_row["recall"]),
        "val_precision": float(best_row["precision"]),
        "val_f1": float(best_row["f1_score"]),
        "val_fpr": float(best_row["fpr"]),
        "val_tp": int(best_row["tp"]),
        "val_fp": int(best_row["fp"]),
        "val_fn": int(best_row["fn"]),
        "val_tn": int(best_row["tn"]),
    }


def optimize_threshold_max_f1(y_val, y_val_prob):
    """Finds the validation threshold maximizing F1-Score."""
    df_scan = scan_thresholds(y_val, y_val_prob)
    best_row = df_scan.sort_values(by=["f1_score", "recall"], ascending=[False, False]).iloc[0]

    return {
        "strategy": "Max F1-Score",
        "optimal_threshold": float(best_row["threshold"]),
        "val_recall": float(best_row["recall"]),
        "val_precision": float(best_row["precision"]),
        "val_f1": float(best_row["f1_score"]),
        "val_fpr": float(best_row["fpr"]),
        "val_tp": int(best_row["tp"]),
        "val_fp": int(best_row["fp"]),
        "val_fn": int(best_row["fn"]),
        "val_tn": int(best_row["tn"]),
    }
