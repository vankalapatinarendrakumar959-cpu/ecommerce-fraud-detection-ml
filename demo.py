"""
Working Demonstration Program (CLI & Interactive Mode)
Loads the calibrated classical ML champion model and predicts transaction risk:
- Displays predicted class (GENUINE vs POTENTIALLY FRAUDULENT)
- Displays fraud probability score, adaptive decision threshold, and risk tier
- Supports automated historical sample audit OR interactive custom input (--interactive)
"""

import argparse
import os
import sys
import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load_champion():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "models_saved", "champion_fraud_detector.joblib")
    if not os.path.exists(model_path):
        print("[Demo] Trained model not found. Running training pipeline first...")
        from train_and_evaluate import run_experiment
        run_experiment()
    return joblib.load(model_path)


def predict_transaction(txn_dict, package):
    """Transforms a raw transaction dict and predicts fraud class + probability score."""
    model = package["model"]
    preprocessor = package["preprocessor"]
    threshold = float(package["optimal_threshold"])

    df_raw = pd.DataFrame([txn_dict])
    for col in package["raw_feature_cols"]:
        if col not in df_raw.columns:
            df_raw[col] = 0.0

    df_aligned = df_raw[package["raw_feature_cols"]]
    X_proc = preprocessor.transform(df_aligned)

    fraud_prob = float(model.predict_proba(X_proc)[0, 1])
    is_fraud = int(fraud_prob >= threshold)

    if fraud_prob < min(0.05, threshold):
        risk_tier = "LOW RISK"
        action = "APPROVE (Seamless Checkout)"
    elif fraud_prob < threshold:
        risk_tier = "MODERATE RISK (Below Adaptive Cutoff)"
        action = "APPROVE with Passive Monitoring"
    elif fraud_prob < 0.70:
        risk_tier = "ELEVATED RISK (Above Adaptive Cutoff)"
        action = "CHALLENGE (Step-Up OTP / 3D Secure)"
    else:
        risk_tier = "HIGH / CRITICAL RISK"
        action = "DECLINE or MANUAL FRAUD REVIEW"

    return {
        "fraud_probability": fraud_prob,
        "optimal_threshold": threshold,
        "is_fraud_predicted": is_fraud,
        "classification": "POTENTIALLY FRAUDULENT" if is_fraud else "GENUINE",
        "risk_tier": risk_tier,
        "recommended_action": action,
    }


def print_result_card(txn_dict, result, title="TRANSACTION RISK ASSESSMENT"):
    print("\n" + "=" * 66)
    print(f" {title}")
    print("=" * 66)
    preview_keys = [k for k in ["Time", "Amount", "V1", "V2", "V3", "V4", "V14", "V17"] if k in txn_dict]
    if not preview_keys:
        preview_keys = list(txn_dict.keys())[:8]
    print(" Key Transaction Features:")
    for k in preview_keys:
        val = txn_dict[k]
        print(f"   - {k:<14}: {val:.4f}" if isinstance(val, (int, float)) else f"   - {k:<14}: {val}")
    print("-" * 66)
    print(f" Predicted Class          : {result['classification']}")
    print(f" Fraud Risk Score         : {result['fraud_probability'] * 100:.2f}%")
    print(f" Adaptive Cutoff          : {result['optimal_threshold'] * 100:.2f}%")
    print(f" Risk Tier                : {result['risk_tier']}")
    print(f" Recommended Action       : {result['recommended_action']}")
    print("=" * 66)


def run_sample_demos(package):
    metadata = package.get("metadata", {})
    data_path = metadata.get("data_path", "")

    print("\n" + "=" * 66)
    print("  CLASSICAL ML FRAUD DETECTION — HISTORICAL SAMPLE AUDIT")
    print("=" * 66)
    print(f" Champion Model      : {package['model_name']}")
    print(f" Adaptive Threshold  : {package['optimal_threshold']:.4f}")
    print(f" Dataset             : {os.path.basename(data_path) if data_path else 'N/A'}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    fallback_path = os.path.join(base_dir, "data", "sample_new_transactions.csv")
    chosen_path = data_path if (data_path and os.path.exists(data_path)) else fallback_path

    if os.path.exists(chosen_path):
        df_real = pd.read_csv(chosen_path)
        target_col = metadata.get("target_col", "Class")
        if target_col not in df_real.columns:
            target_col = "Class"
        drop_cols = [c for c in [target_col, "payment_url", "url", "URL"] if c in df_real.columns]
        genuine_pool = df_real[df_real[target_col] == 0]
        fraud_pool = df_real[df_real[target_col] == 1]

        idx_g = 42 if len(genuine_pool) > 42 else 0
        idx_f1 = 10 if len(fraud_pool) > 10 else 0
        idx_f2 = 25 if len(fraud_pool) > 25 else (1 if len(fraud_pool) > 1 else 0)
        cases = [
            ("SCENARIO 1: HISTORICAL GENUINE TRANSACTION (True Label = 0)", genuine_pool.iloc[idx_g].drop(labels=drop_cols).to_dict()),
            ("SCENARIO 2: HISTORICAL FRAUD TRANSACTION (True Label = 1)", fraud_pool.iloc[idx_f1].drop(labels=drop_cols).to_dict()),
            ("SCENARIO 3: SECOND HISTORICAL FRAUD CASE (True Label = 1)", fraud_pool.iloc[idx_f2].drop(labels=drop_cols).to_dict()),
        ]
    else:
        cases = [
            ("FALLBACK ZERO-VECTOR TRANSACTION", {col: 0.0 for col in package["raw_feature_cols"]}),
        ]

    for title, txn in cases:
        res = predict_transaction(txn, package)
        print_result_card(txn, res, title)


def run_interactive_input(package):
    print("\n" + "=" * 66)
    print("  INTERACTIVE TRANSACTION ENTRY MODE")
    print("  Enter values (press Enter to use default 0.0 / baseline)")
    print("=" * 66)
    txn = {}
    for col in package["raw_feature_cols"]:
        raw = input(f"  {col} [0.0]: ").strip()
        txn[col] = float(raw) if raw else 0.0
    res = predict_transaction(txn, package)
    print_result_card(txn, res, "CUSTOM TRANSACTION PREDICTION")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fraud Detection Classical ML Demo")
    parser.add_argument("--interactive", action="store_true", help="Enter transaction features manually")
    args = parser.parse_args()

    pkg = load_champion()
    if args.interactive:
        run_interactive_input(pkg)
    else:
        run_sample_demos(pkg)
