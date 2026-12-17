# Adaptive E-Commerce Transaction Fraud Detection & Phishing Link Verification

A classical Machine Learning project that detects fraudulent payment transactions and suspicious checkout/phishing URLs while minimizing false alarms on genuine customers via validation-based threshold tuning.

## Key Features
- **3-Model Classical ML Comparison:** Evaluates `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier` on the exact same stratified 60/20/20 split (`src/models.py`).
- **Imbalance Handling & Threshold Tuning:** Compares unweighted baselines against `class_weight="balanced"` and tunes probability cutoffs on validation data to maximize Fraud Recall while keeping False Positive Rate `<= 1.0%` (`src/threshold_tuner.py`).
- **Phishing Link Detection:** Trains a classical ML URL classifier (`TfidfVectorizer` character n-grams + 16 lexical URL features) on labelled URLs to flag suspicious payment links (`src/phishing_detector.py`).
- **Live CSV Upload & Batch Verification:** Upload new labelled CSV datasets to train models live, or upload unseen transaction CSVs (with optional `payment_url` columns) for row-by-row verification (`src/custom_dataset_service.py`, `live_check.py`, `app.py`).

> **Dataset Note:** Main transaction experiments use the ULB / Kaggle Credit Card Fraud Detection benchmark (`284,807` rows, `492` frauds, `0.173%` fraud rate). Because `V1`–`V28` are PCA-anonymized components from European card payments rather than e-commerce order attributes, feature importances reflect anonymized statistical components.

---

## Experimental Results (56,962 Untouched Test Transactions)

| Model & Threshold | Recall | Precision | F1-Score | PR-AUC | False Positive Rate | TP / 98 | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (`0.500`) | 91.84% | 6.13% | 0.1149 | 0.7193 | 2.425% | 90 | 1,379 |
| Logistic Regression (`0.840` tuned) | 88.78% | 16.73% | 0.2816 | 0.7193 | 0.762% | 87 | 433 |
| Random Forest (`0.500`) | 83.67% | 82.83% | 0.8325 | **0.8408** | 0.030% | 82 | 17 |
| Random Forest (`0.060` tuned) | 89.80% | 16.39% | 0.2772 | **0.8408** | 0.790% | 88 | 449 |
| HistGradientBoosting (`0.500`) | 87.76% | 46.24% | 0.6056 | 0.7342 | 0.176% | 86 | 100 |
| HistGradientBoosting (`0.230` tuned) | **90.82%** | 26.33% | 0.4083 | 0.7342 | **0.438%** | 89 | 249 |

- **Phishing Link Classifier (`16,000` unseen URLs):** Logistic Regression (TF-IDF + Lexical) achieved **PR-AUC 0.9619**, **Recall 91.01%**, **Precision 88.18%**.

---

## Quick Start (Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the Web Dashboard (open http://127.0.0.1:5000)
python app.py

# 3. Check a phishing link or score a new CSV batch in CLI
python live_check.py --url "http://paypa1-secure-verify.xyz/login"
python live_check.py --score-csv data/sample_new_transactions.csv

# 4. (Optional) Re-download full raw datasets & retrain from scratch
python download_real_kaggle_dataset.py
python train_and_evaluate.py

# 5. Run unit & integration tests
python -m unittest tests/test_pipeline.py -v
```

---

## Cloud Deployment (Render)

This repository includes `render.yaml` and `Procfile` with pre-trained `.joblib` models in `models_saved/` and sample test data in `data/sample_new_transactions.csv`, so anyone can deploy the live web dashboard on Render's free tier directly from GitHub (`python app.py` binds `0.0.0.0:$PORT` and exposes `/health`).

---

## Repository Structure

```
fraud_detection_ml/
├── app.py                             # Web dashboard (live audit, phishing check, CSV upload)
├── demo.py                            # CLI transaction risk demo
├── live_check.py                      # CLI for URL checks, CSV scoring & new-dataset training
├── train_and_evaluate.py              # Full training, imbalance ablation & threshold tuning
├── download_real_kaggle_dataset.py    # Downloads Kaggle creditcard.csv
├── fraud_detection_experiment.ipynb   # Step-by-step notebook walkthrough
├── requirements.txt                   # Python dependencies
├── Procfile / render.yaml             # Deployment configuration
├── data/
│   ├── sample_new_transactions.csv    # Ready-to-test batch CSV with sample payment URLs
│   └── README_DATA.md                 # Dataset documentation
├── models_saved/
│   ├── champion_fraud_detector.joblib # Saved Random Forest transaction model
│   └── phishing_url_detector.joblib   # Saved Logistic Regression phishing URL model
├── reports/                           # Evaluation CSVs, confusion matrices, PR/ROC & threshold plots
├── src/                               # Modular preprocessing, training, tuning & scoring code
└── tests/test_pipeline.py             # Automated unit & integration tests (8 tests)
```
