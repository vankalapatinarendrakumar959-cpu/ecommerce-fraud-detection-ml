"""
Generates the Jupyter Notebook: fraud_detection_experiment.ipynb
Covers dataset analysis, classical ML model comparison, confusion matrices,
threshold tuning, feature importance, and sample prediction.
"""

import json
import os


def create_notebook():
    nb = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Machine Learning-Based Adaptive E-Commerce Transaction Fraud Detection with False-Positive Reduction\n",
                    "\n",
                    "**Domain:** Machine Learning · Data Science · E-Commerce Security  \n",
                    "**Scope:** Purely Classical Machine Learning (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`)  \n",
                    "**Note on Dataset:** Uses the benchmark Kaggle Credit Card Fraud Detection dataset (`creditcard.csv`, 284,807 transactions). Because features `V1`–`V28` are PCA-anonymized and come from European card transactions rather than an e-commerce storefront, feature-level interpretations reflect anonymized statistical components.\n"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os, sys\n",
                    "import numpy as np\n",
                    "import pandas as pd\n",
                    "import matplotlib.pyplot as plt\n",
                    "import seaborn as sns\n",
                    "from sklearn.metrics import precision_recall_curve, roc_curve, auc, confusion_matrix, average_precision_score\n",
                    "\n",
                    "plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')\n",
                    "print('Environment ready.')"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Dataset Analysis & Leakage-Free Stratified Split\n",
                    "We inspect total rows, missing values, duplicates, and the genuine-versus-fraud distribution before splitting 60% Train / 20% Validation / 20% Untouched Test."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from src.data_loader import load_and_split_data\n",
                    "\n",
                    "X_train, X_val, X_test, y_train, y_val, y_test, metadata = load_and_split_data(\n",
                    "    test_size=0.20, val_size=0.20, split_strategy='stratified', random_state=42\n",
                    ")\n",
                    "audit = metadata['audit']\n",
                    "display(pd.DataFrame([audit]))\n",
                    "\n",
                    "plt.figure(figsize=(6, 4))\n",
                    "bars = plt.bar(['Genuine (0)', 'Fraudulent (1)'], [audit['genuine_count'], audit['fraud_count']], color=['#2563eb', '#dc2626'])\n",
                    "plt.yscale('log')\n",
                    "plt.ylabel('Transaction Count (Log Scale)')\n",
                    "plt.title(f\"Class Distribution (Fraud Rate: {audit['fraud_percentage']:.3f}%)\", fontweight='bold')\n",
                    "for b, c in zip(bars, [audit['genuine_count'], audit['fraud_count']]):\n",
                    "    plt.text(b.get_x() + b.get_width()/2, c * 1.15, f\"{c:,}\", ha='center', fontweight='bold')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Preprocessing (Fit Strictly on Training Data)\n",
                    "`RobustScaler` is applied to `Time` and `Amount` (handling outliers), and `StandardScaler` is applied to `V1`–`V28`."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from src.preprocessor import preprocess_datasets\n",
                    "\n",
                    "X_train_proc, X_val_proc, X_test_proc, preprocessor, feature_names = preprocess_datasets(\n",
                    "    X_train, X_val, X_test\n",
                    ")"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Imbalance Handling Experiment & Classical ML Training\n",
                    "We compare unweighted baselines against `class_weight='balanced'` on the validation set, then train all three models fairly on the same split."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from src.models import get_models, train_models\n",
                    "from src.evaluation import evaluate_predictions, generate_comparison_table\n",
                    "\n",
                    "trained_models, training_times = train_models(get_models(random_state=42, class_weight='balanced'), X_train_proc, y_train)\n",
                    "\n",
                    "val_probs = {}\n",
                    "val_results = {}\n",
                    "for name, model in trained_models.items():\n",
                    "    prob = model.predict_proba(X_val_proc)[:, 1]\n",
                    "    val_probs[name] = prob\n",
                    "    val_results[name] = evaluate_predictions(y_val, (prob >= 0.50).astype(int), prob)\n",
                    "\n",
                    "print('=== Validation Performance at Fixed 0.50 Threshold ===')\n",
                    "display(generate_comparison_table(val_results))"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Threshold Sensitivity Experiment (Validation Data)\n",
                    "We scan thresholds from `0.01` to `0.99` on validation data to maximize Fraud Recall while keeping `FPR <= 1.0%`."
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from src.threshold_tuner import scan_thresholds, optimize_threshold_fpr_constrained\n",
                    "\n",
                    "optimal_thresholds = {}\n",
                    "opt_rows = []\n",
                    "fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))\n",
                    "\n",
                    "for name, prob in val_probs.items():\n",
                    "    opt = optimize_threshold_fpr_constrained(y_val, prob, max_fpr=0.01)\n",
                    "    optimal_thresholds[name] = opt['optimal_threshold']\n",
                    "    opt_rows.append({'Model': name, 'Optimal Threshold': opt['optimal_threshold'], 'Val Recall': opt['val_recall'], 'Val Precision': opt['val_precision'], 'Val F1': opt['val_f1'], 'Val FPR': opt['val_fpr']})\n",
                    "    df_scan = scan_thresholds(y_val, prob)\n",
                    "    ax1.plot(df_scan['threshold'], df_scan['recall'] * 100, lw=2, label=name)\n",
                    "    ax2.plot(df_scan['threshold'], df_scan['fpr'] * 100, lw=2, label=name)\n",
                    "\n",
                    "ax1.set_title('Validation Recall vs. Threshold', fontweight='bold')\n",
                    "ax1.set_xlabel('Threshold'); ax1.set_ylabel('Recall (%)'); ax1.legend()\n",
                    "ax2.axhline(1.0, color='red', linestyle='--', label='FPR <= 1.0% Target')\n",
                    "ax2.set_title('Validation FPR vs. Threshold', fontweight='bold')\n",
                    "ax2.set_xlabel('Threshold'); ax2.set_ylabel('FPR (%)'); ax2.legend()\n",
                    "plt.tight_layout()\n",
                    "plt.show()\n",
                    "\n",
                    "display(pd.DataFrame(opt_rows))"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Untouched Test Set Comparison & Confusion Matrices"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "test_probs = {}\n",
                    "test_default, test_adaptive = {}, {}\n",
                    "\n",
                    "for name, model in trained_models.items():\n",
                    "    p = model.predict_proba(X_test_proc)[:, 1]\n",
                    "    test_probs[name] = p\n",
                    "    t_opt = optimal_thresholds[name]\n",
                    "    test_default[f\"{name} (Default @ 0.50)\"] = evaluate_predictions(y_test, (p >= 0.50).astype(int), p)\n",
                    "    test_adaptive[f\"{name} (Adaptive @ {t_opt:.3f})\"] = evaluate_predictions(y_test, (p >= t_opt).astype(int), p)\n",
                    "\n",
                    "display(pd.concat([generate_comparison_table(test_default), generate_comparison_table(test_adaptive)]))\n",
                    "\n",
                    "fig, axes = plt.subplots(len(trained_models), 2, figsize=(11, 11))\n",
                    "for idx, (name, p) in enumerate(test_probs.items()):\n",
                    "    t_opt = optimal_thresholds[name]\n",
                    "    cm1 = confusion_matrix(y_test, (p >= 0.50).astype(int))\n",
                    "    cm2 = confusion_matrix(y_test, (p >= t_opt).astype(int))\n",
                    "    sns.heatmap(cm1, annot=True, fmt=',d', cmap='Blues', cbar=False, ax=axes[idx, 0], xticklabels=['Genuine', 'Fraud'], yticklabels=['Genuine', 'Fraud'])\n",
                    "    axes[idx, 0].set_title(f\"{name} @ 0.50 (FP={cm1[0,1]:,})\")\n",
                    "    sns.heatmap(cm2, annot=True, fmt=',d', cmap='Greens', cbar=False, ax=axes[idx, 1], xticklabels=['Genuine', 'Fraud'], yticklabels=['Genuine', 'Fraud'])\n",
                    "    axes[idx, 1].set_title(f\"{name} @ {t_opt:.3f} (FP={cm2[0,1]:,})\")\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Interpretability: Random Forest Feature Importance"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from src.explainability import get_feature_importances\n",
                    "\n",
                    "df_imp, method = get_feature_importances(trained_models['Random Forest'], feature_names, top_n=12)\n",
                    "plt.figure(figsize=(9, 5))\n",
                    "sns.barplot(data=df_imp, x='Importance', y='Feature', hue='Feature', palette='viridis', legend=False)\n",
                    "plt.title(f'Random Forest Top 12 Features ({method})', fontweight='bold')\n",
                    "plt.tight_layout()\n",
                    "plt.show()"
                ],
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Transaction Prediction Demonstration"
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from demo import load_champion, predict_transaction, print_result_card\n",
                    "\n",
                    "pkg = load_champion()\n",
                    "sample_txn = X_test.iloc[0].to_dict()\n",
                    "res = predict_transaction(sample_txn, pkg)\n",
                    "print_result_card(sample_txn, res, 'LIVE TRANSACTION PREDICTION DEMO')"
                ],
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14"},
        },
        "nbformat": 4,
        "nbformat_minor": 2,
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fraud_detection_experiment.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"[Notebook] Created: {out_path}")


if __name__ == "__main__":
    create_notebook()
