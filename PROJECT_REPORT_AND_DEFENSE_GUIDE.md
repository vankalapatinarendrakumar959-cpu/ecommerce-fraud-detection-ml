# Project Report & Viva Preparation Notes

**Title:** Machine Learning-Based Adaptive E-Commerce Transaction Fraud Detection with False-Positive Reduction  
**Domain:** Machine Learning · Data Science · E-Commerce Security  
**Algorithms Used:** Classical Machine Learning (`LogisticRegression`, `RandomForestClassifier`, `HistGradientBoostingClassifier`)

---

## 1. Scope & Dataset Disclosure

- **Transaction Dataset:** Kaggle / ULB Credit Card Fraud Detection (`data/creditcard.csv`), containing **284,807** European cardholder transactions (**492** fraudulent, **0.1727%** fraud rate).
- **Important Caveat:** This dataset represents anonymized card-payment transactions (`Time`, `Amount`, and 28 PCA components `V1`–`V28`) rather than an e-commerce storefront order log. Because `V1`–`V28` are PCA-transformed for confidentiality, feature-importance plots identify anonymized components rather than named shopping-cart attributes.
- **Phishing Link Dataset:** Public URL dataset (`data/phishing_site_urls.csv`, 80,000 stratified sample used for training/validation/test) using character n-gram TF-IDF and 16 lexical URL features.
- **System Goal:** Transaction-level fraud screening (`GENUINE` / `POTENTIALLY FRAUDULENT` + probability score) and lexical phishing link screening, evaluated against defined baselines without claiming superiority over commercial platforms whose internal data is private.

---

## 2. Dataset Analysis Summary

Audit results (`reports/dataset_audit.json` & `reports/dataset_class_distribution.png`):
- **Total Transactions:** 284,807 rows, 31 columns (`Time`, `V1`–`V28`, `Amount`, `Class`)
- **Genuine (0):** 284,315 (99.8273%)
- **Fraudulent (1):** 492 (0.1727%)
- **Missing Values:** 0 | **Exact Duplicate Rows:** 1,081
- **Stratified Split (60 / 20 / 20):**
  - Train Set: 170,883 transactions (295 frauds, 0.173%)
  - Validation Set: 56,962 transactions (99 frauds, 0.174%)
  - Untouched Test Set: 56,962 transactions (98 frauds, 0.172%)

---

## 3. Imbalance Handling Experiment (Validation Set @ 0.50)

Saved in `reports/imbalance_ablation_validation.csv`:

| Model | Class Weighting | Recall | Precision | F1-Score | PR-AUC | FPR | TP | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | None (Unweighted) | 52.53% | 82.54% | 0.6420 | 0.7080 | 0.019% | 52 | 11 |
| Logistic Regression | Balanced | 90.91% | 5.98% | 0.1122 | 0.6833 | 2.488% | 90 | 1,415 |
| Random Forest | None (Unweighted) | 70.71% | 94.59% | 0.8092 | 0.8054 | 0.007% | 70 | 4 |
| Random Forest | Balanced | 75.76% | 85.23% | 0.8021 | 0.7956 | 0.023% | 75 | 13 |
| HistGradientBoosting | None (Unweighted) | 54.55% | 62.07% | 0.5806 | 0.4136 | 0.058% | 54 | 33 |
| HistGradientBoosting | Balanced | 80.81% | 54.79% | 0.6531 | 0.7197 | 0.116% | 80 | 66 |

**Observation:** Class weighting increases fraud recall across all three models on validation data (e.g., Logistic Regression rises from 52.53% to 90.91%; HistGradientBoosting rises from 54.55% to 80.81% and improves PR-AUC from 0.4136 to 0.7197), requiring threshold tuning afterward to control false positives.

---

## 4. Model Comparison on Untouched Test Set (56,962 Transactions)

Saved in `reports/test_evaluation_comparison.csv` and `reports/confusion_matrices.png`:

### A. Fixed Default Threshold (0.50)

| Metric | Logistic Regression | Random Forest | HistGradientBoosting |
| :--- | :---: | :---: | :---: |
| **Precision** | 6.13% | **82.83%** | 46.24% |
| **Fraud Recall** | **91.84%** (90/98) | 83.67% (82/98) | 87.76% (86/98) |
| **F1-Score** | 0.1149 | **0.8325** | 0.6056 |
| **PR-AUC** | 0.7193 | **0.8408** | 0.7342 |
| **False-Positive Rate** | 2.425% (1,379 FP) | **0.030%** (17 FP) | 0.176% (100 FP) |

### B. Validation-Tuned Adaptive Threshold (`FPR <= 1.0%` Target)

| Metric | Logistic Regression (`t=0.840`) | Random Forest (`t=0.060`) | HistGradientBoosting (`t=0.230`) |
| :--- | :---: | :---: | :---: |
| **Precision** | 16.73% | 16.39% | **26.33%** |
| **Fraud Recall** | 88.78% (87/98) | 89.80% (88/98) | **90.82%** (89/98) |
| **F1-Score** | 0.2816 | 0.2772 | **0.4083** |
| **PR-AUC** | 0.7193 | **0.8408** | 0.7342 |
| **False-Positive Rate** | 0.762% (433 FP) | 0.790% (449 FP) | **0.438%** (249 FP) |

---

## 5. Threshold Experiment Summary

Saved in `reports/threshold_sensitivity_curves.png` and `reports/validation_threshold_scan.csv`:
- For **Logistic Regression**, shifting from `0.500` to `0.840` reduced test false alarms from **1,379 down to 433** (**68.6% reduction**) while retaining **88.78% recall**.
- For **Random Forest** (selected via highest validation PR-AUC = `0.7956` balanced / test PR-AUC = `0.8408`), lowering the threshold to `0.060` raised recall from **83.67% to 89.80%** while keeping FPR below 1% (`0.790%`).
- **Trade-off Note:** At `0.500`, Random Forest has higher precision (`82.83%`, only `17` FP) with `83.67%` recall, while HistGradientBoosting at `t=0.230` gives the highest recall (`90.82%`) and F1 (`0.4083`) among the tuned `FPR <= 1%` operating points.

---

## 6. Viva Q&A Notes

1. **Why use only Classical ML instead of ANN / Deep Learning?**
   - On tabular transaction data, tree ensembles and regularized linear models train quickly on CPU, avoid overfitting rare fraud counts, and offer interpretable coefficients/Gini importances.
2. **Why not report Accuracy?**
   - Because 99.83% of transactions are genuine, predicting "Genuine" for everything yields 99.83% accuracy and 0% fraud detection. We therefore report Recall, Precision, F1-Score, PR-AUC, and False-Positive Rate.
3. **Why PR-AUC instead of relying only on ROC-AUC?**
   - Because True Negatives exceed 56,000, ROC-AUC remains above 0.95 even when false positives jump into the hundreds. PR-AUC directly evaluates precision vs. recall on the minority fraud class.
4. **How did you prevent data leakage?**
   - `RobustScaler` and `StandardScaler` were fitted strictly on `X_train` (60%), decision thresholds were tuned strictly on `X_val` (20%), model selection used validation PR-AUC, and `X_test` (20%) was scored once at the end.
5. **What is the limitation of the lexical phishing URL detector?**
   - It analyzes URL character n-grams and lexical signals without querying live DNS/WHOIS/SSL certificates or domain allowlists, so genuine brand checkout links can sometimes be over-flagged if spoofed keywords appear in the domain.
