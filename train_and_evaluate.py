"""
Main Training, Evaluation, Class-Weight Comparison, and Adaptive Threshold Tuning Pipeline
Uses ONLY classical Machine Learning algorithms:
1. Logistic Regression (Baseline)
2. Random Forest (Primary Candidate)
3. HistGradientBoosting (Challenger)

Generates all five project deliverables:
1. Dataset analysis (audit JSON/CSV + class distribution chart)
2. Class-weighting vs unweighted baseline comparison + 3-model comparison CSV
3. Confusion matrices (Default 0.50 vs Adaptive Threshold for all 3 models)
4. Threshold sensitivity curve & validation scan CSV
5. Saved champion model artifact for live transaction demonstration
"""

import json
import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_and_split_data
from src.preprocessor import preprocess_datasets
from src.models import get_models, train_models
from src.evaluation import evaluate_predictions, generate_comparison_table
from src.threshold_tuner import optimize_threshold_fpr_constrained, scan_thresholds
from src.explainability import get_feature_importances


def save_dataset_analysis_chart(metadata, reports_dir):
    """Deliverable 1: Dataset genuine-vs-fraud distribution chart & audit JSON."""
    audit = metadata["audit"]
    with open(os.path.join(reports_dir, "dataset_audit.json"), "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    plt.figure(figsize=(6.5, 4.5))
    labels = ["Genuine (0)", "Fraudulent (1)"]
    counts = [audit["genuine_count"], audit["fraud_count"]]
    bars = plt.bar(labels, counts, color=["#2563eb", "#dc2626"], width=0.55)
    plt.yscale("log")
    plt.ylabel("Transaction Count (Log Scale)", fontsize=10)
    plt.title(
        f"Dataset Class Distribution (Fraud Rate: {audit['fraud_percentage']:.3f}%)",
        fontsize=12,
        fontweight="bold",
    )
    for bar, cnt in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt * 1.15,
            f"{cnt:,}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "dataset_class_distribution.png"), dpi=200)
    plt.close()


def save_confusion_matrices_plot(y_test, test_probs, optimal_thresholds, reports_dir):
    """Deliverable 3: Confusion matrices comparing Default 0.50 vs Adaptive threshold."""
    model_names = list(test_probs.keys())
    fig, axes = plt.subplots(len(model_names), 2, figsize=(11, 4 * len(model_names)))

    for row_idx, name in enumerate(model_names):
        prob = test_probs[name]
        t_opt = optimal_thresholds[name]

        cm_def = confusion_matrix(y_test, (prob >= 0.50).astype(int), labels=[0, 1])
        cm_opt = confusion_matrix(y_test, (prob >= t_opt).astype(int), labels=[0, 1])

        ax1 = axes[row_idx, 0]
        sns.heatmap(
            cm_def,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            ax=ax1,
            xticklabels=["Genuine", "Fraud"],
            yticklabels=["Genuine", "Fraud"],
        )
        ax1.set_title(f"{name} @ Fixed 0.50\nFP: {cm_def[0, 1]:,} | TP: {cm_def[1, 1]:,}", fontweight="bold")
        ax1.set_xlabel("Predicted")
        ax1.set_ylabel("Actual")

        ax2 = axes[row_idx, 1]
        sns.heatmap(
            cm_opt,
            annot=True,
            fmt=",d",
            cmap="Greens",
            cbar=False,
            ax=ax2,
            xticklabels=["Genuine", "Fraud"],
            yticklabels=["Genuine", "Fraud"],
        )
        ax2.set_title(
            f"{name} @ Adaptive {t_opt:.3f}\nFP: {cm_opt[0, 1]:,} | TP: {cm_opt[1, 1]:,}",
            fontweight="bold",
        )
        ax2.set_xlabel("Predicted")
        ax2.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "confusion_matrices.png"), dpi=200)
    plt.close()


def save_threshold_experiment_plot(y_val, val_probs, optimal_thresholds, max_fpr, reports_dir):
    """Deliverable 4: Threshold sensitivity curve (Recall & FPR across thresholds)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    all_scans = []
    for name, prob in val_probs.items():
        df_scan = scan_thresholds(y_val, prob)
        df_scan.insert(0, "Model", name)
        all_scans.append(df_scan)

        ax1.plot(df_scan["threshold"], df_scan["recall"] * 100, lw=2, label=name)
        ax2.plot(df_scan["threshold"], df_scan["fpr"] * 100, lw=2, label=name)
        t_opt = optimal_thresholds[name]
        ax1.axvline(t_opt, linestyle=":", alpha=0.6)
        ax2.axvline(t_opt, linestyle=":", alpha=0.6)

    pd.concat(all_scans, ignore_index=True).to_csv(
        os.path.join(reports_dir, "validation_threshold_scan.csv"), index=False
    )

    ax1.set_title("Validation Fraud Recall vs. Decision Threshold", fontweight="bold")
    ax1.set_xlabel("Probability Threshold")
    ax1.set_ylabel("Fraud Recall (%)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.axhline(max_fpr * 100, color="red", linestyle="--", label=f"Target Constraint (FPR <= {max_fpr*100:.1f}%)")
    ax2.set_title("Validation False-Positive Rate vs. Decision Threshold", fontweight="bold")
    ax2.set_xlabel("Probability Threshold")
    ax2.set_ylabel("False Positive Rate (%)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "threshold_sensitivity_curves.png"), dpi=200)
    plt.close()


def generate_evaluation_plots(trained_models, test_probs, y_test, feature_names, reports_dir):
    """Generates PR curves, ROC curves, and Random Forest feature importance chart."""
    plt.figure(figsize=(8, 6))
    for name, prob in test_probs.items():
        precision, recall, _ = precision_recall_curve(y_test, prob)
        ap = auc(recall, precision)
        plt.plot(recall, precision, lw=2, label=f"{name} (PR-AUC = {ap:.4f})")
    plt.xlabel("Recall (Fraud Detection Rate)", fontsize=11)
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=11)
    plt.title("Precision-Recall Curve Comparison (Untouched Test Set)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower left", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "precision_recall_curves.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 6))
    for name, prob in test_probs.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (ROC-AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle=":", label="Random Baseline (0.50)")
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall)", fontsize=11)
    plt.title("ROC Curve Comparison (Untouched Test Set)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "roc_curves.png"), dpi=200)
    plt.close()

    if "Random Forest" in trained_models:
        df_imp, method = get_feature_importances(trained_models["Random Forest"], feature_names, top_n=12)
        if not df_imp.empty:
            plt.figure(figsize=(10, 6))
            sns.barplot(data=df_imp, x="Importance", y="Feature", hue="Feature", palette="viridis", legend=False)
            plt.title(f"Random Forest Top 12 Features ({method})", fontsize=12, fontweight="bold")
            plt.xlabel("Relative Importance Score", fontsize=11)
            plt.ylabel("Feature (PCA Anonymized / Transaction)", fontsize=11)
            plt.tight_layout()
            plt.savefig(os.path.join(reports_dir, "random_forest_feature_importance.png"), dpi=200)
            plt.close()


def run_experiment(data_path=None, max_fpr_constraint=0.01, split_strategy="stratified"):
    print("=" * 80)
    print("  E-COMMERCE / TRANSACTION FRAUD DETECTION PIPELINE (CLASSICAL ML ONLY)")
    print("  Adaptive Threshold Optimization & False-Positive Reduction")
    print("=" * 80)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models_saved")
    reports_dir = os.path.join(base_dir, "reports")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # 1. Load & Audit Data
    X_train, X_val, X_test, y_train, y_val, y_test, metadata = load_and_split_data(
        data_path=data_path, test_size=0.20, val_size=0.20, split_strategy=split_strategy, random_state=42
    )
    save_dataset_analysis_chart(metadata, reports_dir)

    # 2. Preprocess strictly on Train
    X_train_proc, X_val_proc, X_test_proc, preprocessor, feature_names = preprocess_datasets(
        X_train, X_val, X_test
    )

    # 3. Imbalance Experiment: Unweighted Baseline vs Balanced Class Weighting (on Validation)
    print("\n" + "-" * 80)
    print("IMBALANCE ABLATION: Unweighted Baseline vs. Class-Weighted Models (Validation @ 0.50)")
    print("-" * 80)
    unweighted_models, _ = train_models(get_models(random_state=42, class_weight=None), X_train_proc, y_train)
    unweighted_val_results = {}
    for name, model in unweighted_models.items():
        prob = model.predict_proba(X_val_proc)[:, 1]
        unweighted_val_results[f"{name} (Unweighted)"] = evaluate_predictions(y_val, (prob >= 0.50).astype(int), prob)

    # 4. Train Balanced Classical ML Models
    print("\n" + "-" * 80)
    print("PHASE 1: TRAINING CLASS-WEIGHTED CLASSICAL ML MODELS")
    print("-" * 80)
    trained_models, training_times = train_models(
        get_models(random_state=42, class_weight="balanced"), X_train_proc, y_train
    )

    val_probs = {}
    balanced_val_results = {}
    for name, model in trained_models.items():
        prob = model.predict_proba(X_val_proc)[:, 1]
        val_probs[name] = prob
        m = evaluate_predictions(y_val, (prob >= 0.50).astype(int), prob)
        m["Training Time (s)"] = training_times[name]
        balanced_val_results[f"{name} (Balanced)"] = m

    df_ablation = pd.concat([
        generate_comparison_table(unweighted_val_results),
        generate_comparison_table(balanced_val_results),
    ])
    df_ablation.to_csv(os.path.join(reports_dir, "imbalance_ablation_validation.csv"))
    print(df_ablation[["Recall", "Precision", "F1-Score", "PR-AUC", "False Positive Rate (FPR)", "TP", "FP"]].to_string())

    # 5. Adaptive Threshold Optimization on Validation Set
    print("\n" + "-" * 80)
    print(f"PHASE 2: ADAPTIVE THRESHOLD TUNING ON VALIDATION (Constraint: FPR <= {max_fpr_constraint*100:.1f}%)")
    print("-" * 80)
    optimal_thresholds = {}
    for name, prob in val_probs.items():
        opt = optimize_threshold_fpr_constrained(y_val, prob, max_fpr=max_fpr_constraint)
        optimal_thresholds[name] = opt["optimal_threshold"]
        print(
            f"  [{name}] Optimal Threshold: {opt['optimal_threshold']:.4f} | "
            f"Val Recall: {opt['val_recall']*100:.2f}% | Val FPR: {opt['val_fpr']*100:.3f}% | "
            f"Val Precision: {opt['val_precision']*100:.2f}% | Val F1: {opt['val_f1']:.4f}"
        )

    save_threshold_experiment_plot(y_val, val_probs, optimal_thresholds, max_fpr_constraint, reports_dir)

    # 6. Final Unbiased Evaluation on Untouched Test Set
    print("\n" + "=" * 80)
    print("PHASE 3: FINAL TEST SET EVALUATION (Untouched 20% Holdout Data)")
    print("=" * 80)

    test_probs = {}
    final_default_results = {}
    final_adaptive_results = {}

    for name, model in trained_models.items():
        prob_test = model.predict_proba(X_test_proc)[:, 1]
        test_probs[name] = prob_test

        res_def = evaluate_predictions(y_test, (prob_test >= 0.50).astype(int), prob_test)
        res_def["Threshold"] = 0.50
        final_default_results[f"{name} (Default @ 0.50)"] = res_def

        t_opt = optimal_thresholds[name]
        res_opt = evaluate_predictions(y_test, (prob_test >= t_opt).astype(int), prob_test)
        res_opt["Threshold"] = t_opt
        final_adaptive_results[f"{name} (Adaptive @ {t_opt:.3f})"] = res_opt

    df_test_default = generate_comparison_table(final_default_results)
    df_test_adaptive = generate_comparison_table(final_adaptive_results)

    print("\n>>> TEST SET PERFORMANCE (Fixed 0.50 Threshold):")
    print(df_test_default.to_string())
    print("\n>>> TEST SET PERFORMANCE (Adaptive Validation-Tuned Threshold):")
    print(df_test_adaptive.to_string())

    combined_test = pd.concat([df_test_default, df_test_adaptive], axis=0)
    combined_test.to_csv(os.path.join(reports_dir, "test_evaluation_comparison.csv"))

    # 7. Select Champion Model strictly by Validation PR-AUC (so test set does not leak into selection!)
    best_model_name = max(
        trained_models.keys(),
        key=lambda m: balanced_val_results[f"{m} (Balanced)"]["PR-AUC"],
    )
    best_model = trained_models[best_model_name]
    best_threshold = optimal_thresholds[best_model_name]
    champ_test_metrics = final_adaptive_results[f"{best_model_name} (Adaptive @ {best_threshold:.3f})"]

    print("\n" + "=" * 80)
    print(f"CHOSEN CHAMPION MODEL (selected via Validation PR-AUC): {best_model_name}")
    print(f"Adaptive Decision Threshold: {best_threshold:.4f}")
    print(f"Test PR-AUC:    {champ_test_metrics['PR-AUC']:.4f}")
    print(f"Test Recall:    {champ_test_metrics['Recall']*100:.2f}% ({champ_test_metrics['TP']}/{champ_test_metrics['TP'] + champ_test_metrics['FN']})")
    print(f"Test Precision: {champ_test_metrics['Precision']*100:.2f}%")
    print(f"Test FPR:       {champ_test_metrics['False Positive Rate (FPR)']*100:.3f}% (FP={champ_test_metrics['FP']:,})")
    print("=" * 80)

    package = {
        "model": best_model,
        "model_name": best_model_name,
        "preprocessor": preprocessor,
        "optimal_threshold": best_threshold,
        "feature_names": feature_names,
        "raw_feature_cols": list(X_train.columns),
        "metadata": metadata,
        "test_summary": champ_test_metrics,
    }
    joblib.dump(package, os.path.join(models_dir, "champion_fraud_detector.joblib"))

    # 8. Save Plots
    save_confusion_matrices_plot(y_test, test_probs, optimal_thresholds, reports_dir)
    generate_evaluation_plots(trained_models, test_probs, y_test, feature_names, reports_dir)
    print(f"[Artifact] All reports and plots saved in: {reports_dir}")

    return combined_test, package


if __name__ == "__main__":
    run_experiment()
