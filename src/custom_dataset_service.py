"""
Dynamic Dataset Ingestion & Live Transaction Batch Scoring Service
Allows the user to:
1. Upload/point to ANY new labelled transaction CSV dataset -> auto-detect schema,
   train Logistic Regression, Random Forest, and HistGradientBoosting live, tune threshold,
   and save/activate it for live transaction checks.
2. Upload/pass ANY new transaction CSV batch (labelled or unlabelled) -> verify every row
   as GENUINE or POTENTIALLY FRAUDULENT with calibrated probability scores (and optional URL phishing check!).
"""

import os
import pandas as pd
import numpy as np
import joblib

from src.data_loader import load_and_split_data
from src.preprocessor import preprocess_datasets
from src.models import get_models, train_models
from src.evaluation import evaluate_predictions, generate_comparison_table
from src.threshold_tuner import optimize_threshold_fpr_constrained
from src.phishing_detector import load_phishing_detector, predict_url


def detect_target_column(df):
    """Auto-detects binary fraud label column if present."""
    candidates = ["Class", "is_fraud", "fraud", "isFraud", "label", "Label", "target", "Target"]
    for c in candidates:
        if c in df.columns:
            return c
    # Check if last column is binary 0/1
    last_col = df.columns[-1]
    unique_vals = set(df[last_col].dropna().unique().tolist())
    if unique_vals.issubset({0, 1, "0", "1", False, True}):
        return last_col
    return None


def train_on_new_dataset(csv_path, target_col=None, max_fpr=0.01, save_as_active=True):
    """
    Loads a brand-new CSV dataset, trains all 3 classical ML models, optimizes
    decision thresholds on validation data, and returns full test comparison metrics.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    df_check = pd.read_csv(csv_path)
    if target_col is None:
        target_col = detect_target_column(df_check)
    if target_col is None or target_col not in df_check.columns:
        raise ValueError(
            "Could not auto-detect binary target column (e.g., Class, is_fraud, fraud, isFraud, label). "
            f"Available columns: {list(df_check.columns)}"
        )

    # Normalize binary labels to 0/1 if strings like 'fraud'/'genuine' exist
    if df_check[target_col].dtype == object:
        norm = df_check[target_col].astype(str).str.strip().str.lower()
        df_check[target_col] = norm.isin(["1", "true", "fraud", "bad", "yes", "fraudulent"]).astype(int)
        temp_norm_path = csv_path + ".normalized.tmp.csv"
        df_check.to_csv(temp_norm_path, index=False)
        load_path = temp_norm_path
    else:
        temp_norm_path = None
        load_path = csv_path

    try:
        X_train, X_val, X_test, y_train, y_val, y_test, metadata = load_and_split_data(
            data_path=load_path, test_size=0.20, val_size=0.20, random_state=42
        )
    finally:
        if temp_norm_path and os.path.exists(temp_norm_path):
            os.remove(temp_norm_path)

    metadata["data_path"] = csv_path
    X_train_proc, X_val_proc, X_test_proc, preprocessor, feature_names = preprocess_datasets(
        X_train, X_val, X_test
    )

    trained_models, _ = train_models(get_models(random_state=42, class_weight="balanced"), X_train_proc, y_train)

    val_probs = {}
    val_pr_aucs = {}
    optimal_thresholds = {}

    for name, model in trained_models.items():
        p_val = model.predict_proba(X_val_proc)[:, 1]
        val_probs[name] = p_val
        m_val = evaluate_predictions(y_val, (p_val >= 0.50).astype(int), p_val)
        val_pr_aucs[name] = m_val["PR-AUC"]
        opt = optimize_threshold_fpr_constrained(y_val, p_val, max_fpr=max_fpr)
        optimal_thresholds[name] = opt["optimal_threshold"]

    test_results = {}
    for name, model in trained_models.items():
        p_test = model.predict_proba(X_test_proc)[:, 1]
        t_opt = optimal_thresholds[name]
        test_results[f"{name} (Default @ 0.50)"] = evaluate_predictions(y_test, (p_test >= 0.50).astype(int), p_test)
        res_opt = evaluate_predictions(y_test, (p_test >= t_opt).astype(int), p_test)
        res_opt["Threshold"] = t_opt
        test_results[f"{name} (Adaptive @ {t_opt:.3f})"] = res_opt

    df_comp = generate_comparison_table(test_results)
    best_name = max(val_pr_aucs.keys(), key=lambda m: val_pr_aucs[m])
    best_thresh = optimal_thresholds[best_name]
    champ_metrics = test_results[f"{best_name} (Adaptive @ {best_thresh:.3f})"]

    package = {
        "model": trained_models[best_name],
        "model_name": best_name,
        "preprocessor": preprocessor,
        "optimal_threshold": best_thresh,
        "feature_names": feature_names,
        "raw_feature_cols": list(X_train.columns),
        "metadata": metadata,
        "test_summary": champ_metrics,
    }

    if save_as_active:
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        models_dir = os.path.join(base_dir, "models_saved")
        reports_dir = os.path.join(base_dir, "reports")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(reports_dir, exist_ok=True)
        joblib.dump(package, os.path.join(models_dir, "champion_fraud_detector.joblib"))
        df_comp.to_csv(os.path.join(reports_dir, "custom_dataset_evaluation.csv"))

    return package, df_comp


def score_transaction_csv(csv_path, package, url_column=None):
    """
    Scores an uploaded CSV batch of transactions using the active classical ML model.
    If a URL column exists (or is provided), also checks phishing links per row.
    If true labels exist in the CSV, reports accuracy/recall/FPR verification against ground truth!
    """
    df = pd.read_csv(csv_path)
    target_col = detect_target_column(df)

    # Align features to model schema
    raw_cols = package["raw_feature_cols"]
    X_in = pd.DataFrame(index=df.index)
    missing_cols = []
    for col in raw_cols:
        if col in df.columns:
            X_in[col] = df[col]
        else:
            X_in[col] = 0.0
            missing_cols.append(col)

    X_proc = package["preprocessor"].transform(X_in[raw_cols])
    probs = package["model"].predict_proba(X_proc)[:, 1]
    thresh = float(package["optimal_threshold"])
    preds = (probs >= thresh).astype(int)

    df_out = df.copy()
    df_out["ml_fraud_probability"] = np.round(probs, 4)
    df_out["ml_threshold_used"] = thresh
    df_out["ml_prediction"] = np.where(preds == 1, "POTENTIALLY FRAUDULENT", "GENUINE")

    # Optional URL / Phishing Link Check if column exists
    if url_column is None:
        for cand in ["url", "URL", "payment_url", "checkout_url", "link", "domain"]:
            if cand in df.columns:
                url_column = cand
                break

    if url_column and url_column in df.columns:
        phish_pkg = load_phishing_detector()
        url_statuses = []
        url_scores = []
        for u in df[url_column].fillna("").astype(str):
            if u.strip():
                ures = predict_url(u, phish_pkg)
                url_statuses.append(ures["classification"])
                url_scores.append(round(ures["phishing_probability"], 4))
            else:
                url_statuses.append("NO_URL")
                url_scores.append(0.0)
        df_out["url_phishing_probability"] = url_scores
        df_out["url_verdict"] = url_statuses
        df_out["combined_verdict"] = np.where(
            (preds == 1) | (df_out["url_verdict"] == "PHISHING / SUSPICIOUS LINK"),
            "HIGH RISK (FRAUD OR PHISHING LINK)",
            "VERIFIED GENUINE",
        )

    summary = {
        "total_checked": int(len(df_out)),
        "flagged_fraud_count": int(np.sum(preds == 1)),
        "genuine_count": int(np.sum(preds == 0)),
        "missing_expected_columns": missing_cols,
        "url_column_checked": url_column,
    }

    if target_col and target_col in df.columns:
        y_true = df[target_col].astype(int).values
        summary["ground_truth_metrics"] = evaluate_predictions(y_true, preds, probs)

    return df_out, summary
