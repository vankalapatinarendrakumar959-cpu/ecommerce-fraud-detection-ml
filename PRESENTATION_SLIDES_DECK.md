# Presentation Deck & Speaker Script

**Title:** Machine Learning-Based Adaptive E-Commerce Transaction Fraud Detection with False-Positive Reduction  
**Domain:** Machine Learning · Data Science · E-Commerce Security  

---

## Slide 1: Title & Project Goal
- **Goal:** Detect fraudulent transactions from historical labelled records (`Genuine` vs. `Fraud`) while minimizing false alarms on genuine customers.
- **Approach:** Strictly classical Machine Learning (`Logistic Regression`, `Random Forest`, `HistGradientBoosting`) with leakage-free preprocessing and validation-based threshold optimization.

> **Speaker Script:**  
> "Our project improves standard transaction fraud classifiers by comparing three classical ML algorithms, handling severe class imbalance, and optimizing decision thresholds on validation data to reduce false positives."

---

## Slide 2: Why Classical ML & Why Not Accuracy Alone?
- **Extreme Class Imbalance:** Only **492 of 284,807** transactions (`0.1727%`) in `creditcard.csv` are fraudulent.
- **Accuracy Paradox:** Predicting every transaction as genuine achieves `99.83%` accuracy while missing `100%` of fraud.
- **Metrics Used:** **Precision**, **Fraud Recall**, **F1-Score**, **PR-AUC**, **ROC-AUC**, and **False-Positive Rate (FPR)**.

---

## Slide 3: Dataset & Leakage-Free Pipeline
- **Dataset:** ULB / Kaggle Credit Card Fraud Detection (`284,807` rows, `31` columns, `0` missing values, `1,081` exact duplicates).
- **Disclosure:** Features `V1`–`V28` are PCA-anonymized components from European card payments, not named e-commerce order attributes.
- **60 / 20 / 20 Stratified Split:**
  - Train: `170,883` (`295` frauds) — `RobustScaler` & `StandardScaler` fitted strictly here.
  - Validation: `56,962` (`99` frauds) — used for class-weight ablation, threshold tuning, and model selection.
  - Untouched Test: `56,962` (`98` frauds) — scored only once after locking thresholds.

---

## Slide 4: Imbalance Handling Experiment (Validation @ 0.50)
- **Logistic Regression:** Unweighted Recall `52.53%` → Balanced Recall `90.91%`
- **Random Forest:** Unweighted Recall `70.71%` → Balanced Recall `75.76%`
- **HistGradientBoosting:** Unweighted Recall `54.55%` → Balanced Recall `80.81%` (PR-AUC jumped from `0.4136` to `0.7197`)

---

## Slide 5: Adaptive Threshold Optimization (`FPR <= 1.0%`)
- Fixed `0.50` thresholds ignore cost asymmetry under class weighting.
- We scan `t` in `[0.01, 0.99]` on the validation set to maximize Recall subject to `FPR <= 1.0%`:
  - Logistic Regression: `t = 0.840`
  - Random Forest: `t = 0.060`
  - HistGradientBoosting: `t = 0.230`

---

## Slide 6: Untouched Test Set Results (`56,962` Transactions)

| Model | Threshold | Recall | Precision | F1-Score | PR-AUC | FPR | TP / 98 | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Default) | 0.500 | 91.84% | 6.13% | 0.1149 | 0.7193 | 2.425% | 90 | 1,379 |
| Logistic Regression (Adaptive) | 0.840 | 88.78% | 16.73% | 0.2816 | 0.7193 | 0.762% | 87 | 433 |
| Random Forest (Default) | 0.500 | 83.67% | 82.83% | 0.8325 | **0.8408** | 0.030% | 82 | 17 |
| Random Forest (Adaptive) | 0.060 | 89.80% | 16.39% | 0.2772 | **0.8408** | 0.790% | 88 | 449 |
| HistGradientBoosting (Default) | 0.500 | 87.76% | 46.24% | 0.6056 | 0.7342 | 0.176% | 86 | 100 |
| HistGradientBoosting (Adaptive) | 0.230 | **90.82%** | 26.33% | 0.4083 | 0.7342 | 0.438% | 89 | 249 |

- **Key Result 1:** Adaptive thresholding reduced Logistic Regression false positives by **68.6%** (`1,379` → `433`).
- **Key Result 2:** Random Forest achieved the highest Validation & Test PR-AUC (`0.8408`), and tuning raised its recall from `83.67%` to `89.80%` while staying under `1.0%` FPR (`0.790%`).

---

## Slide 7: Working Demo & Repository Artifacts
- Live CLI risk scorer (`demo.py` & `demo.py --interactive`)
- Local web dashboard (`app.py`)
- Interactive notebook (`fraud_detection_experiment.ipynb`)
- Automated unit & integration tests (`tests/test_pipeline.py`)
- Charts in `reports/`: class distribution, confusion matrices, threshold sensitivity, PR curves, ROC curves, and Random Forest feature importance.
